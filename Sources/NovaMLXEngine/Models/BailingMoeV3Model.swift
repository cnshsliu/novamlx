import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXLLM

// Ling 3.x (Bailing MoE V3): KDA linear attention + gated MLA, 512-expert MoE.
// Port of mlx-lm `bailing_moe_v3` plus the trained per-layer SwiGLU clamp
// (`expert_swiglu_limit_list` / `share_expert_swiglu_limit_list`).
// Shares `model_type: bailing_hybrid` with Ling 2.x; see `isV3Config`.

private func bailingV3Log(_ message: String) {
    FileHandle.standardError.write(Data("[BailingMoeV3] \(message)\n".utf8))
}

// MARK: - Configuration

public struct BailingMoeV3Configuration: Codable, Sendable {
    var hiddenSize: Int
    var hiddenLayers: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var moeSharedExpertIntermediateSize: Int
    var attentionHeads: Int
    var numExperts: Int
    var numExpertsPerTok: Int
    var numSharedExperts: Int
    var firstKDenseReplace: Int
    var nGroup: Int
    var topkGroup: Int
    var routedScalingFactor: Float
    var layerGroupSize: Int
    var headDim: Int
    var qLoraRank: Int?
    var kvLoraRank: Int
    var qkNopeHeadDim: Int
    var qkRopeHeadDim: Int
    var vHeadDim: Int
    var shortConvKernelSize: Int
    var kdaLowerBound: Float
    var rmsNormEps: Float
    var ropeTheta: Float
    var ropeScaling: [String: StringOrNumber]?
    var maxPositionEmbeddings: Int
    var vocabularySize: Int
    var tieWordEmbeddings: Bool
    var expertSwigluLimits: [Float]
    var sharedSwigluLimits: [Float]
    /// NextN (MTP) layers appended after the trunk: `model.layers.<hiddenLayers>.*`.
    var numNextnPredictLayers: Int

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case moeSharedExpertIntermediateSize = "moe_shared_expert_intermediate_size"
        case attentionHeads = "num_attention_heads"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case numSharedExperts = "num_shared_experts"
        case firstKDenseReplace = "first_k_dense_replace"
        case nGroup = "n_group"
        case topkGroup = "topk_group"
        case routedScalingFactor = "routed_scaling_factor"
        case layerGroupSize = "layer_group_size"
        case headDim = "head_dim"
        case qLoraRank = "q_lora_rank"
        case kvLoraRank = "kv_lora_rank"
        case qkNopeHeadDim = "qk_nope_head_dim"
        case qkRopeHeadDim = "qk_rope_head_dim"
        case vHeadDim = "v_head_dim"
        case shortConvKernelSize = "short_conv_kernel_size"
        case kdaLowerBound = "kda_lower_bound"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeScaling = "rope_scaling"
        case maxPositionEmbeddings = "max_position_embeddings"
        case vocabularySize = "vocab_size"
        case tieWordEmbeddings = "tie_word_embeddings"
        case expertSwigluLimits = "expert_swiglu_limit_list"
        case sharedSwigluLimits = "share_expert_swiglu_limit_list"
        case numNextnPredictLayers = "num_nextn_predict_layers"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func int(_ k: CodingKeys, _ d: Int) throws -> Int { try c.decodeIfPresent(Int.self, forKey: k) ?? d }
        func flt(_ k: CodingKeys, _ d: Float) throws -> Float { try c.decodeIfPresent(Float.self, forKey: k) ?? d }
        hiddenSize = try int(.hiddenSize, 1536)
        hiddenLayers = try int(.hiddenLayers, 24)
        intermediateSize = try int(.intermediateSize, 4608)
        moeIntermediateSize = try int(.moeIntermediateSize, 512)
        moeSharedExpertIntermediateSize = try int(.moeSharedExpertIntermediateSize, 512)
        attentionHeads = try int(.attentionHeads, 16)
        numExperts = try int(.numExperts, 128)
        numExpertsPerTok = try int(.numExpertsPerTok, 8)
        numSharedExperts = try int(.numSharedExperts, 1)
        firstKDenseReplace = try int(.firstKDenseReplace, 1)
        nGroup = try int(.nGroup, 8)
        topkGroup = try int(.topkGroup, 4)
        routedScalingFactor = try flt(.routedScalingFactor, 2.5)
        layerGroupSize = try int(.layerGroupSize, 4)
        headDim = try int(.headDim, 128)
        qLoraRank = try c.decodeIfPresent(Int.self, forKey: .qLoraRank)
        kvLoraRank = try int(.kvLoraRank, 512)
        qkNopeHeadDim = try int(.qkNopeHeadDim, 128)
        qkRopeHeadDim = try int(.qkRopeHeadDim, 64)
        vHeadDim = try int(.vHeadDim, 128)
        shortConvKernelSize = try int(.shortConvKernelSize, 4)
        kdaLowerBound = try flt(.kdaLowerBound, -5)
        rmsNormEps = try flt(.rmsNormEps, 1e-6)
        ropeTheta = try flt(.ropeTheta, 6_000_000)
        ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        maxPositionEmbeddings = try int(.maxPositionEmbeddings, 131072)
        vocabularySize = try int(.vocabularySize, 157184)
        tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        expertSwigluLimits = try c.decodeIfPresent([Float].self, forKey: .expertSwigluLimits) ?? []
        sharedSwigluLimits = try c.decodeIfPresent([Float].self, forKey: .sharedSwigluLimits) ?? []
        numNextnPredictLayers = try int(.numNextnPredictLayers, 0)
    }

    func isLinear(_ layer: Int) -> Bool {
        !((layer + 1) % layerGroupSize == 0
            || layer >= hiddenLayers / layerGroupSize * layerGroupSize)
    }

    static func limit(_ list: [Float], _ layer: Int) -> Float? {
        guard layer < list.count, list[layer] != 0 else { return nil }
        return list[layer]
    }

    /// Ling 3.x configs carry KDA keys; Ling 2.x `bailing_hybrid` configs do not.
    public static func isV3Config(_ data: Data) -> Bool {
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        if let arch = json["architectures"] as? [String], arch.contains("BailingMoeV3ForCausalLM") {
            return true
        }
        return json["kda_lower_bound"] != nil || json["no_kda_lora"] != nil
    }
}

// MARK: - Gated delta (vector gate)

/// Metal kernel for the gated delta rule with a per-dimension gate
/// `g: [B, T, Hv, Dk]`. Mirrors mlx-lm `_make_gated_delta_kernel(vectorized=True)`.
private let bailingV3VecGatedDeltaKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
    name: "bailing_v3_gated_delta_vec",
    inputNames: ["q", "k", "v", "g", "beta", "state_in", "T"],
    outputNames: ["y", "state_out"],
    source: """
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;
        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;
        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
        }
        auto g_ = g + (b_idx * T * Hv + hv_idx) * Dk;
        auto beta_ = beta + b_idx * T * Hv;
        for (int t = 0; t < T; ++t) {
          float kv_mem = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] * static_cast<float>(g_[s_idx]);
            kv_mem += state[i] * static_cast<float>(k_[s_idx]);
          }
          kv_mem = simd_sum(kv_mem);
          auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
          float out = 0.0f;
          for (int i = 0; i < n_per_t; ++i) {
            auto s_idx = n_per_t * dk_idx + i;
            state[i] = state[i] + static_cast<float>(k_[s_idx]) * delta;
            out += state[i] * static_cast<float>(q_[s_idx]);
          }
          out = simd_sum(out);
          if (thread_index_in_simdgroup == 0) { y[dv_idx] = static_cast<InT>(out); }
          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv;
          g_ += Hv * Dk; beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
        }
    """)

/// `q, k, v: [B, T, H, D]`, `a: [B, T, H, Dk]`, `b: [B, T, H]`. Returns `(y, state)`.
/// q/k must already be normalized (see `bailingV3NormalizeQK`).
private func bailingV3GatedDelta(
    q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, b: MLXArray,
    aLog: MLXArray, dtBias: MLXArray, lowerBound: Float, state: MLXArray?
) -> (MLXArray, MLXArray) {
    let (batch, length, hk, dk) = (k.dim(0), k.dim(1), k.dim(2), k.dim(3))
    let (hv, dv) = (v.dim(2), v.dim(3))
    precondition(dk % 32 == 0, "Bailing V3 KDA needs head_dim % 32 == 0")
    let beta = sigmoid(b.asType(.float32))
    // compute_lower_bound_g: exp(lb * sigmoid(exp(A_log) * (a + dt_bias)))
    let g = MLX.exp(
        MLXArray(lowerBound)
            * sigmoid(MLX.exp(aLog.asType(.float32)) * (a.asType(.float32) + dtBias.asType(.float32))))
    var s = state ?? MLXArray.zeros([batch, hv, dv, dk], dtype: .float32)
    if s.dtype != .float32 { s = s.asType(.float32) }
    let out = bailingV3VecGatedDeltaKernel(
        [q, k, v, g, beta, s, MLXArray(length)],
        template: [
            ("InT", q.dtype), ("StT", DType.float32),
            ("Dk", dk), ("Dv", dv), ("Hk", hk), ("Hv", hv),
        ],
        grid: (32, dv, batch * hv),
        threadGroup: (32, 4, 1),
        outputShapes: [[batch, length, hv, dv], s.shape],
        outputDTypes: [q.dtype, .float32])
    return (out[0], out[1])
}

/// mlx-lm `normalize_qk`: L2-normalize, fold `Dk**-0.5` into q.
private func bailingV3NormalizeQK(_ q: MLXArray, _ k: MLXArray, headDim: Int) -> (MLXArray, MLXArray) {
    let inv = pow(Float(headDim), -0.5)
    let eps: Float = 1e-6 * inv * inv
    let ones = MLXArray.ones([headDim], dtype: q.dtype)
    let qn = (inv * inv) * MLXFast.rmsNorm(q, weight: ones, eps: eps)
    let kn = inv * MLXFast.rmsNorm(k, weight: ones, eps: eps)
    return (qn, kn)
}

// MARK: - KDA layer

final class BailingV3KDA: Module {
    let numHeads: Int
    let headDim: Int
    let projectionSize: Int
    let convKernel: Int
    let lowerBound: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "q_conv1d") var qConv: Conv1d
    @ModuleInfo(key: "k_conv1d") var kConv: Conv1d
    @ModuleInfo(key: "v_conv1d") var vConv: Conv1d
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "f_proj") var fProj: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "g_proj") var gProj: Linear
    @ModuleInfo(key: "o_norm") var oNorm: RMSNorm
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ args: BailingMoeV3Configuration) {
        numHeads = args.attentionHeads
        headDim = args.headDim
        projectionSize = numHeads * headDim
        convKernel = args.shortConvKernelSize
        lowerBound = args.kdaLowerBound
        let h = args.hiddenSize, p = projectionSize
        _qProj.wrappedValue = Linear(h, p, bias: false)
        _kProj.wrappedValue = Linear(h, p, bias: false)
        _vProj.wrappedValue = Linear(h, p, bias: false)
        func conv() -> Conv1d {
            Conv1d(inputChannels: p, outputChannels: p, kernelSize: args.shortConvKernelSize,
                   groups: p, bias: false)
        }
        _qConv.wrappedValue = conv()
        _kConv.wrappedValue = conv()
        _vConv.wrappedValue = conv()
        _aLog.wrappedValue = MLXArray.zeros([numHeads], dtype: .float32)
        _fProj.wrappedValue = Linear(h, p, bias: false)
        _dtBias.wrappedValue = MLXArray.zeros([p], dtype: .float32)
        _bProj.wrappedValue = Linear(h, numHeads, bias: false)
        _gProj.wrappedValue = Linear(h, p, bias: false)
        _oNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _oProj.wrappedValue = Linear(p, h, bias: false)
        super.init()
    }

    private func causalConv(_ conv: Conv1d, _ x: MLXArray, history: MLXArray?) -> (MLXArray, MLXArray) {
        let keep = convKernel - 1
        let prev = history ?? MLXArray.zeros([x.dim(0), keep, x.dim(-1)], dtype: x.dtype)
        let input = concatenated([prev, x], axis: 1)
        let end = input.dim(1)
        let next = input[0..., (end - keep)..<end, 0...]
        return (silu(conv(input)), next)
    }

    /// Cache-free step. `convState` is the packed `[B, kernel-1, 3p]` history and
    /// `recState` the `[B, Hv, Dv, Dk]` recurrent state (nil before the first token).
    /// Returns the output and the two updated states, so the compiled decode path can
    /// pass the state through its arguments instead of mutating a cache.
    func forward(input: MLXArray, convState: MLXArray?, recState: MLXArray?) -> (
        MLXArray, MLXArray, MLXArray
    ) {
        let (batch, length) = (input.dim(0), input.dim(1))
        let p = projectionSize
        if let fused = fusedPrefill(input: input, length: length, batch: batch, convState: convState, recState: recState) {
            return fused
        }
        let (q0, qNext) = causalConv(qConv, qProj(input), history: convState.map { $0[0..., 0..., 0..<p] })
        let (k0, kNext) = causalConv(kConv, kProj(input), history: convState.map { $0[0..., 0..., p..<(2 * p)] })
        let (v0, vNext) = causalConv(vConv, vProj(input), history: convState.map { $0[0..., 0..., (2 * p)..<(3 * p)] })
        let shape = [batch, length, numHeads, headDim]
        let (q, k) = bailingV3NormalizeQK(q0.reshaped(shape), k0.reshaped(shape), headDim: headDim)
        let v = v0.reshaped(shape)
        let (output, state) = bailingV3GatedDelta(
            q: q, k: k, v: v,
            a: fProj(input).reshaped(shape),
            b: bProj(input),
            aLog: aLog.reshaped([numHeads, 1]),
            dtBias: dtBias.reshaped([numHeads, headDim]),
            lowerBound: lowerBound,
            state: recState)
        let gate = sigmoid(gProj(input).reshaped(shape).asType(.float32))
        let normed = oNorm(output)
        let gated = normed * gate.asType(normed.dtype)
        return (
            oProj(gated.reshaped([batch, length, p])),
            concatenated([qNext, kNext, vNext], axis: -1),
            state
        )
    }

    /// Prefill (more than one token) through the ported oMLX kernels: one fused
    /// dispatch each for conv+SiLU+L2 and for the norm-gate epilogue, and the
    /// recurrence with the gate computed while staging (BailingV3KDAKernels).
    /// 128-wide heads, batch 1, half precision, 4-tap conv; nil keeps the stock path.
    private func fusedPrefill(
        input: MLXArray, length: Int, batch: Int, convState: MLXArray?, recState: MLXArray?
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard length > 1, BailingV3KDAKernels.recurrence != .stock,
              !BailingV3KDAKernels.fusedDisabledForTesting,
              ProcessInfo.processInfo.environment["NOVAMLX_BAILINGV3_KDA_FUSED"] != "0",
              headDim == 128, convKernel == 4, batch == 1,
              input.dtype == .bfloat16 || input.dtype == .float16
        else { return nil }
        let shape = [batch, length, numHeads, headDim]
        let mixed = concatenated([qProj(input), kProj(input), vProj(input)], axis: -1)
        let c = 3 * projectionSize
        let convWeights = concatenated([qConv.weight, kConv.weight, vConv.weight], axis: 0)
            .reshaped([c, convKernel])
        let convHistory = convState ?? MLXArray.zeros([batch, convKernel - 1, c], dtype: input.dtype)
        let (q, k, v, nextConv) = BailingV3KDAKernels.prework(
            mixed: mixed, convState: convHistory, convWeights: convWeights,
            qScale: pow(Float(headDim), -0.5), length: length, heads: numHeads, dim: headDim)
        guard
            let (y, state) = BailingV3KDAKernels.recurrence(
                q: q, k: k, v: v,
                a: fProj(input).reshaped(shape),
                beta: sigmoid(bProj(input)),
                aLog: aLog, dtBias: dtBias, lowerBound: lowerBound,
                state: recState ?? MLXArray.zeros([batch, numHeads, headDim, headDim], dtype: .float32),
                config: BailingV3KDAKernels.recurrence)
        else { return nil }
        let gated = BailingV3KDAKernels.normGate(
            y: y, gate: gProj(input).reshaped(shape), normWeight: oNorm.weight, eps: oNorm.eps,
            heads: numHeads, dim: headDim)
        return (oProj(gated), nextConv, state)
    }

    func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
        let (output, convState, recState) = forward(input: x, convState: cache?[0], recState: cache?[1])
        if let cache {
            cache[0] = convState
            cache[1] = recState
            cache.advance(x.dim(1))
        }
        return output
    }
}

// MARK: - MultiLinear (absorbed kv_b_proj)

final class BailingV3MultiLinear: Module, Quantizable {
    let inputDims: Int
    let outputDims: Int
    let numHeads: Int
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(inputDims: Int, outputDims: Int, numHeads: Int) {
        self.inputDims = inputDims
        self.outputDims = outputDims
        self.numHeads = numHeads
        _weight.wrappedValue = MLXArray.zeros([numHeads, outputDims, inputDims])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, transpose: Bool = true) -> MLXArray {
        transpose ? x.matmul(weight.swappedAxes(-1, -2)) : x.matmul(weight)
    }

    // Kept unquantized: sanitize dequantizes kv_b_proj before the split.
    func toQuantized(groupSize: Int, bits: Int, mode: QuantizationMode) -> Module { self }
}

// MARK: - Gated MLA

final class BailingV3MLA: Module {
    let numHeads: Int
    let qkNope: Int
    let qkRope: Int
    let qkHead: Int
    let vHead: Int
    let kvLoraRank: Int
    let scale: Float
    let rope: RoPELayer
    let hasQLora: Bool

    @ModuleInfo(key: "q_proj") var qProj: Linear?
    @ModuleInfo(key: "q_a_proj") var qAProj: Linear?
    @ModuleInfo(key: "q_a_layernorm") var qALayerNorm: RMSNorm?
    @ModuleInfo(key: "q_b_proj") var qBProj: Linear?
    @ModuleInfo(key: "kv_a_proj_with_mqa") var kvAProj: Linear
    @ModuleInfo(key: "kv_a_layernorm") var kvALayerNorm: RMSNorm
    @ModuleInfo(key: "embed_q") var embedQ: BailingV3MultiLinear
    @ModuleInfo(key: "unembed_out") var unembedOut: BailingV3MultiLinear
    @ModuleInfo(key: "g_proj") var gProj: Linear
    @ModuleInfo(key: "dense") var dense: Linear

    init(_ args: BailingMoeV3Configuration) {
        numHeads = args.attentionHeads
        qkNope = args.qkNopeHeadDim
        qkRope = args.qkRopeHeadDim
        qkHead = qkNope + qkRope
        vHead = args.vHeadDim
        kvLoraRank = args.kvLoraRank
        var s = pow(Float(qkHead), -0.5)
        if let rs = args.ropeScaling,
           case .float(let mAll)? = rs["mscale_all_dim"] ?? nil, mAll != 0 {
            var factor: Float = 1
            if case .float(let f)? = rs["factor"] ?? nil { factor = f }
            if case .int(let f)? = rs["factor"] ?? nil { factor = Float(f) }
            let m: Float = factor <= 1 ? 1 : 0.1 * mAll * log(factor) + 1
            s *= m * m
        }
        scale = s
        let h = args.hiddenSize
        if let r = args.qLoraRank {
            hasQLora = true
            _qAProj.wrappedValue = Linear(h, r, bias: false)
            _qALayerNorm.wrappedValue = RMSNorm(dimensions: r, eps: args.rmsNormEps)
            _qBProj.wrappedValue = Linear(r, numHeads * qkHead, bias: false)
        } else {
            hasQLora = false
            _qProj.wrappedValue = Linear(h, numHeads * qkHead, bias: false)
        }
        _kvAProj.wrappedValue = Linear(h, kvLoraRank + qkRope, bias: false)
        _kvALayerNorm.wrappedValue = RMSNorm(dimensions: kvLoraRank, eps: args.rmsNormEps)
        _embedQ.wrappedValue = BailingV3MultiLinear(inputDims: qkNope, outputDims: kvLoraRank, numHeads: numHeads)
        _unembedOut.wrappedValue = BailingV3MultiLinear(inputDims: kvLoraRank, outputDims: vHead, numHeads: numHeads)
        _gProj.wrappedValue = Linear(h, numHeads, bias: false)
        _dense.wrappedValue = Linear(numHeads * vHead, h, bias: false)
        rope = initializeRope(
            dims: qkRope, base: args.ropeTheta, traditional: true,
            scalingConfig: args.ropeScaling, maxPositionEmbeddings: args.maxPositionEmbeddings)
        super.init()
    }

    /// Everything before the KV-cache write for the absorbed (decode) form:
    /// `(queries [B,H,1,kv_lora_rank], q_pe, k_pe, kv latent, gate)`.
    func projectPreRope(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) {
        let (batch, length) = (x.dim(0), x.dim(1))
        let qFull = projectQueries(x)
        let q = qFull.reshaped(batch, length, numHeads, qkHead).transposed(0, 2, 1, 3)
        let qParts = split(q, indices: [qkNope], axis: -1)
        let compressed = split(kvAProj(x), indices: [kvLoraRank], axis: -1)
        let kvLatent = expandedDimensions(kvALayerNorm(compressed[0]), axis: 1)
        let kPe = compressed[1].reshaped(batch, length, 1, qkRope).transposed(0, 2, 1, 3)
        let gate = sigmoid(gProj(x).asType(.float32)).asType(qFull.dtype)
        return (embedQ(qParts[0]), qParts[1], kPe, kvLatent, gate)
    }

    private func projectQueries(_ x: MLXArray) -> MLXArray {
        if hasQLora, let qA = qAProj, let qN = qALayerNorm, let qB = qBProj {
            return qB(qN(qA(x)))
        }
        return qProj!(x)
    }

    /// Attention output `[B, H, 1, Dv]` -> `[B, 1, hidden]`, ready for the residual add.
    func postAttention(x: MLXArray, attention: MLXArray, gate: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        var output = unembedOut(attention).transposed(0, 2, 1, 3)  // [B, L, H, Dv]
        output = output * expandedDimensions(gate, axis: -1)
        return dense(output.reshaped(batch, length, -1))
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let qFull: MLXArray
        if hasQLora, let qA = qAProj, let qN = qALayerNorm, let qB = qBProj {
            qFull = qB(qN(qA(x)))
        } else {
            qFull = qProj!(x)
        }
        let q = qFull.reshaped(batch, length, numHeads, qkHead).transposed(0, 2, 1, 3)
        let qParts = split(q, indices: [qkNope], axis: -1)
        var qNope = qParts[0]
        var qPe = qParts[1]

        let compressed = split(kvAProj(x), indices: [kvLoraRank], axis: -1)
        var kvLatent = expandedDimensions(kvALayerNorm(compressed[0]), axis: 1)
        var kPe = compressed[1].reshaped(batch, length, 1, qkRope).transposed(0, 2, 1, 3)

        let offset = cache?.offset ?? 0
        qPe = applyRotaryPosition(rope, to: qPe, offset: cache?.ropeOffset)
        kPe = applyRotaryPosition(rope, to: kPe, offset: cache?.ropeOffset)

        if let cache {
            (kvLatent, kPe) = cache.update(keys: kvLatent, values: kPe)
        }

        var peScores = matmul(qPe * scale, kPe.swappedAxes(-1, -2))  // [B, H, L, S]
        if length > 1 {
            let total = kvLatent.dim(2)
            let rows = MLXArray(Int32(offset)..<Int32(offset + length)).reshaped([length, 1])
            let cols = MLXArray(Int32(0)..<Int32(total)).reshaped([1, total])
            let causal = (cols .<= rows).reshaped([1, 1, length, total])
            peScores = MLX.where(causal, peScores, MLXArray(-Float.greatestFiniteMagnitude).asType(peScores.dtype))
        }

        var output: MLXArray
        if length == 1 {
            qNope = embedQ(qNope)
            output = MLXFast.scaledDotProductAttention(
                queries: qNope, keys: kvLatent, values: kvLatent, scale: scale, mask: peScores)
            output = unembedOut(output)
        } else {
            let keys = embedQ(kvLatent, transpose: false)
            let values = unembedOut(kvLatent)
            output = MLXFast.scaledDotProductAttention(
                queries: qNope, keys: keys, values: values, scale: scale, mask: peScores)
        }
        output = output.transposed(0, 2, 1, 3)  // [B, L, H, Dv]
        let gate = sigmoid(gProj(x).asType(.float32)).asType(output.dtype)
        output = output * expandedDimensions(gate, axis: -1)
        return dense(output.reshaped(batch, length, -1))
    }
}

// MARK: - MLP / MoE

private func bailingV3SwiGLU(_ gate: MLXArray, _ up: MLXArray, limit: Float?) -> MLXArray {
    guard let limit else { return silu(gate) * up }
    // vLLM / HF: silu(gate).clamp(max=L) * up.clamp(-L, L)
    return MLX.minimum(silu(gate), MLXArray(limit).asType(gate.dtype))
        * MLX.clip(up, min: MLXArray(-limit).asType(up.dtype), max: MLXArray(limit).asType(up.dtype))
}

final class BailingV3MLP: Module {
    let limit: Float?
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hidden: Int, intermediate: Int, limit: Float?) {
        self.limit = limit
        _gateProj.wrappedValue = Linear(hidden, intermediate, bias: false)
        _upProj.wrappedValue = Linear(hidden, intermediate, bias: false)
        _downProj.wrappedValue = Linear(intermediate, hidden, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(bailingV3SwiGLU(gateProj(x), upProj(x), limit: limit))
    }
}

final class BailingV3Gate: Module {
    let topK: Int
    let nGroup: Int
    let topkGroup: Int
    let routedScalingFactor: Float
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray

    init(_ args: BailingMoeV3Configuration) {
        topK = args.numExpertsPerTok
        nGroup = args.nGroup
        topkGroup = args.topkGroup
        routedScalingFactor = args.routedScalingFactor
        _weight.wrappedValue = MLXArray.zeros([args.numExperts, args.hiddenSize])
        _expertBias.wrappedValue = MLXArray.zeros([args.numExperts])
        super.init()
    }

    /// `x: [N, D]` -> `(indices [N, k], weights [N, k] float32)`
    func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let logits = x.asType(.float32).matmul(weight.asType(.float32).transposed())
        let scores = sigmoid(logits)
        var routing = scores + expertBias.asType(.float32)
        if nGroup > 1 && topkGroup < nGroup {
            let n = routing.dim(0)
            let perGroup = routing.dim(-1) / nGroup
            routing = routing.reshaped(n, nGroup, perGroup)
            let groupScores = top(routing, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let drop = nGroup - topkGroup
            var groupIdx = argPartition(groupScores, kth: drop - 1, axis: -2)[0..., ..<drop, 0...]
            groupIdx = broadcast(groupIdx, to: [n, drop, perGroup])
            routing = putAlong(routing, stopGradient(groupIdx), values: MLXArray(-Float.infinity), axis: -2)
            routing = routing.reshaped(n, -1)
        }
        let inds = stopGradient(argPartition(-routing, kth: topK - 1, axis: -1)[.ellipsis, ..<topK])
        var selected = takeAlong(scores, inds, axis: -1)
        selected = selected / (selected.sum(axis: -1, keepDims: true) + 1e-20)
        return (inds, selected * routedScalingFactor)
    }
}

final class BailingV3SwitchGLU: Module {
    let limit: Float?
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(hidden: Int, intermediate: Int, experts: Int, limit: Float?) {
        self.limit = limit
        _gateProj.wrappedValue = SwitchLinear(inputDims: hidden, outputDims: intermediate, numExperts: experts, bias: false)
        _upProj.wrappedValue = SwitchLinear(inputDims: hidden, outputDims: intermediate, numExperts: experts, bias: false)
        _downProj.wrappedValue = SwitchLinear(inputDims: intermediate, outputDims: hidden, numExperts: experts, bias: false)
        super.init()
    }

    /// `x: [N, D]`, `indices/weights: [N, k]` -> `[N, D]`
    func callAsFunction(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let xExp = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        var xIn = xExp
        if doSort {
            (xIn, idx, inverseOrder) = gatherSort(x: xExp, indices: indices)
        }
        let gate = gateProj(xIn, idx, sortedIndices: doSort)
        let up = upProj(xIn, idx, sortedIndices: doSort)
        var out = downProj(bailingV3SwiGLU(gate, up, limit: limit), idx, sortedIndices: doSort)
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        let squeezed = MLX.squeezed(out, axis: -2)
        return (squeezed * weights.asType(squeezed.dtype)[.ellipsis, .newAxis]).sum(axis: -2)
    }
}

final class BailingV3MoE: Module {
    @ModuleInfo(key: "gate") var gate: BailingV3Gate
    @ModuleInfo(key: "switch_mlp") var switchMLP: BailingV3SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: BailingV3MLP

    init(_ args: BailingMoeV3Configuration, layer: Int) {
        _gate.wrappedValue = BailingV3Gate(args)
        _switchMLP.wrappedValue = BailingV3SwitchGLU(
            hidden: args.hiddenSize, intermediate: args.moeIntermediateSize, experts: args.numExperts,
            limit: BailingMoeV3Configuration.limit(args.expertSwigluLimits, layer))
        _sharedExperts.wrappedValue = BailingV3MLP(
            hidden: args.hiddenSize,
            intermediate: args.moeSharedExpertIntermediateSize * args.numSharedExperts,
            limit: BailingMoeV3Configuration.limit(args.sharedSwigluLimits, layer))
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, l, d) = (x.dim(0), x.dim(1), x.dim(2))
        let flat = x.reshaped(-1, d)
        let (indices, weights) = gate(flat)
        let routed = switchMLP(flat, indices: indices, weights: weights).reshaped(b, l, d).asType(x.dtype)
        return routed + sharedExperts(x)
    }
}

// MARK: - Decoder

final class BailingV3DecoderLayer: Module {
    let isLinear: Bool
    @ModuleInfo(key: "attention") var attention: Module
    @ModuleInfo(key: "mlp") var mlp: Module
    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: BailingMoeV3Configuration, layer: Int) {
        isLinear = args.isLinear(layer)
        _attention.wrappedValue = isLinear ? BailingV3KDA(args) : BailingV3MLA(args)
        if layer >= args.firstKDenseReplace {
            _mlp.wrappedValue = BailingV3MoE(args, layer: layer)
        } else {
            _mlp.wrappedValue = BailingV3MLP(
                hidden: args.hiddenSize, intermediate: args.intermediateSize,
                limit: BailingMoeV3Configuration.limit(args.sharedSwigluLimits, layer))
        }
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
        let normed = inputLayerNorm(x)
        let r: MLXArray
        if isLinear {
            r = (attention as! BailingV3KDA)(normed, cache: cache as? MambaCache)
        } else {
            r = (attention as! BailingV3MLA)(normed, cache: cache)
        }
        let h = x + r
        return h + mlpForward(postAttentionLayerNorm(h))
    }

    // MARK: - Compiled decode bodies (static shapes; cache writes stay outside)

    /// One KDA layer with its state passed in and out: `(hidden out, conv state, rec state)`.
    func linearLayerBody(x: MLXArray, convState: MLXArray, recState: MLXArray) -> (
        MLXArray, MLXArray, MLXArray
    ) {
        let (attention, newConvState, newRecState) = (attention as! BailingV3KDA).forward(
            input: inputLayerNorm(x), convState: convState, recState: recState)
        let hiddenStates = x + attention
        return (
            hiddenStates + mlpForward(postAttentionLayerNorm(hiddenStates)),
            newConvState,
            newRecState
        )
    }

    /// MLA projections before RoPE and the KV write: `(queries, q_pe, k_pe, kv latent, gate)`.
    func attentionPreBody(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray, MLXArray, MLXArray) {
        (attention as! BailingV3MLA).projectPreRope(inputLayerNorm(x))
    }

    func attentionPostBody(x: MLXArray, attn: MLXArray, gate: MLXArray) -> MLXArray {
        let projected = (attention as! BailingV3MLA).postAttention(x: x, attention: attn, gate: gate)
        let hiddenStates = x + projected
        return hiddenStates + mlpForward(postAttentionLayerNorm(hiddenStates))
    }

    private func mlpForward(_ x: MLXArray) -> MLXArray {
        if let moe = mlp as? BailingV3MoE { return moe(x) }
        return (mlp as! BailingV3MLP)(x)
    }
}

public final class BailingMoeV3Inner: Module {
    @ModuleInfo(key: "word_embeddings") var wordEmbeddings: Embedding
    let layers: [BailingV3DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    /// Single-token decode is split at every MLA layer (its KV cache grows each token and
    /// cannot be written inside a compiled function); the KDA layers in between are compiled
    /// with their state passed through the arguments. Same scheme as Qwen3Next.
    private let decodeSegments: [CompiledDecodeSegment]
    private let compiledSegments: CompiledDecodeSegmentCache
    private let useCompiledDecode: Bool

    /// Number of scheduled single-token compiled segments (traced lazily on first decode).
    var compiledDecodeSegmentCount: Int { decodeSegments.count }

    func releaseCompiledDecode() { compiledSegments.release() }

    init(_ args: BailingMoeV3Configuration) {
        _wordEmbeddings.wrappedValue = Embedding(embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        let layers = (0..<args.hiddenLayers).map { BailingV3DecoderLayer(args, layer: $0) }
        self.layers = layers
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        let segments = CompiledDecodeSegment.schedule(linearLayers: layers.map(\.isLinear))
        decodeSegments = segments
        compiledSegments = CompiledDecodeSegmentCache(count: segments.count)
        useCompiledDecode = ProcessInfo.processInfo.environment["NOVAMLX_BAILINGV3_EAGER"] == nil
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, useCompiledDecode: useCompiledDecode)
    }

    /// Internal opt-out lets correctness tests compare both paths on the same weights.
    func forward(_ inputs: MLXArray, cache: [KVCache]?, useCompiledDecode: Bool) -> MLXArray {
        // TIE hooks swap Linear/SwitchLinear weights on every call; a compiled
        // trace would keep replaying the weights it captured. Eager under TIE.
        let tiered = TierHooks.switchLinearSyncHook != nil || TierHooks.linearSyncHook != nil
        if useCompiledDecode, !tiered, inputs.dim(1) == 1, let cache,
           let output = decodeStep(inputs, cache)
        {
            return output
        }
        var h = wordEmbeddings(inputs)
        for (i, layer) in layers.enumerated() {
            h = layer(h, cache: cache?[i])
        }
        return norm(h)
    }

    // MARK: - Compiled decode segments

    /// Flat arguments: `[hidden] (+ [attention, gate] after an MLA layer) + [conv, rec]*`.
    /// Returns `[hidden] + [conv, rec]* (+ [queries, q_pe, k_pe, kv latent, gate] before one)`.
    private func segmentBody(at index: Int, _ arguments: [MLXArray]) -> [MLXArray] {
        let segment = decodeSegments[index]
        var hiddenStates = arguments[0]

        if let post = segment.attentionPostLayer {
            hiddenStates = layers[post].attentionPostBody(
                x: hiddenStates, attn: arguments[1], gate: arguments[2])
        }

        var states: [MLXArray] = []
        for (stateIndex, layerIndex) in segment.linearLayers.enumerated() {
            let inputIndex = segment.stateInputOffset + 2 * stateIndex
            let (output, convState, recState) = layers[layerIndex].linearLayerBody(
                x: hiddenStates,
                convState: arguments[inputIndex],
                recState: arguments[inputIndex + 1])
            hiddenStates = output
            states.append(convState)
            states.append(recState)
        }

        if let pre = segment.attentionPreLayer {
            let (queries, qPe, kPe, kvLatent, gate) = layers[pre].attentionPreBody(hiddenStates)
            return [hiddenStates] + states + [queries, qPe, kPe, kvLatent, gate]
        }

        if index == decodeSegments.count - 1 {
            hiddenStates = norm(hiddenStates)
        }
        return [hiddenStates] + states
    }

    /// One eligible single-token step through the compiled segments. Returns nil when a
    /// mask or a cache implementation needs the general path.
    private func decodeStep(_ inputs: MLXArray, _ cache: [KVCache]) -> MLXArray? {
        let embedded = wordEmbeddings(inputs)
        guard embedded.dtype == .float16 || embedded.dtype == .bfloat16 else { return nil }
        guard cache.count == layers.count else { return nil }
        if let firstLinear = layers.firstIndex(where: \.isLinear),
           createSSMMask(h: inputs, cache: cache[firstLinear] as? MambaCache) != nil
        {
            return nil
        }
        for (index, layer) in layers.enumerated() {
            if layer.isLinear, !(layer.attention is BailingV3KDA) {
                bailingV3Log("compiled decode off: layer \(index) attention is \(type(of: layer.attention)), not BailingV3KDA")
                return nil
            }
        }

        var mambaCaches = [MambaCache?](repeating: nil, count: layers.count)
        for (index, layer) in layers.enumerated() {
            if layer.isLinear {
                guard let mambaCache = cache[index] as? MambaCache,
                      mambaCache[0] != nil, mambaCache[1] != nil
                else { return nil }
                mambaCaches[index] = mambaCache
            } else {
                guard layer.attention is BailingV3MLA else {
                    bailingV3Log("compiled decode off: layer \(index) attention is \(type(of: layer.attention)), not BailingV3MLA")
                    return nil
                }
                let kvCache = cache[index]
                guard usesPlainAttentionCacheRoute(kvCache),
                      case .none = createAttentionMask(h: inputs, cache: kvCache)
                else { return nil }
            }
        }

        var carry = embedded
        var pendingAttention: [MLXArray] = []

        for (segmentIndex, segment) in decodeSegments.enumerated() {
            var arguments = [carry] + pendingAttention
            for layerIndex in segment.linearLayers {
                let mambaCache = mambaCaches[layerIndex]!
                arguments.append(mambaCache[0]!)
                arguments.append(mambaCache[1]!)
            }

            let outputs = compiledSegments.call(
                at: segmentIndex, arguments: arguments
            ) { [unowned self] arguments in
                segmentBody(at: segmentIndex, arguments)
            }

            carry = outputs[0]
            for (stateIndex, layerIndex) in segment.linearLayers.enumerated() {
                let mambaCache = mambaCaches[layerIndex]!
                mambaCache[0] = outputs[1 + 2 * stateIndex]
                mambaCache[1] = outputs[2 + 2 * stateIndex]
                mambaCache.advance(1)
            }

            pendingAttention = []
            if let pre = segment.attentionPreLayer {
                let o = segment.attentionOutputOffset
                let attention = attentionCacheStep(
                    layer: pre,
                    queries: outputs[o],
                    qPe: outputs[o + 1],
                    kPe: outputs[o + 2],
                    kvLatent: outputs[o + 3],
                    cache: cache[pre])
                pendingAttention = [attention, outputs[o + 4]]
            }
        }

        return carry
    }

    /// RoPE, KV growth and SDPA are the dynamic boundary between two compiled segments.
    private func attentionCacheStep(
        layer: Int, queries: MLXArray, qPe: MLXArray, kPe: MLXArray, kvLatent: MLXArray,
        cache: KVCache
    ) -> MLXArray {
        let attention = layers[layer].attention as! BailingV3MLA
        let offset = cache.ropeOffset
        let qRope = applyRotaryPosition(attention.rope, to: qPe, offset: offset)
        let kRope = applyRotaryPosition(attention.rope, to: kPe, offset: offset)
        let (keys, values) = cache.update(keys: kvLatent, values: kRope)
        let peScores = matmul(qRope * attention.scale, values.swappedAxes(-1, -2))
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: keys, scale: attention.scale, mask: peScores)
    }
}

// MARK: - NextN (MTP) head

/// Ling's multi-token-prediction layer (`model.layers.<hiddenLayers>.*`, DeepSeek-V3
/// style): given the trunk's final-normed hidden at position t and the embedding of
/// token t+1, it predicts token t+2.
///
///     x = eh_proj(concat([enorm(embed(t+1)), hnorm(h_t)]))
///     out = final_layernorm(decoder_layer(x))      // one MLA + MoE layer, own KV cache
///     logits = lm_head(out)
///
/// The order inside the concat follows the official weights and oMLX's bailing_hybrid
/// port (embed first). The layer index is `hiddenLayers`, which `isLinear` maps to an
/// MLA layer, so the head's cache is a single `KVCacheSimple`.
public final class BailingV3MTPHead: Module {
    @ModuleInfo(key: "enorm") var eNorm: RMSNorm
    @ModuleInfo(key: "hnorm") var hNorm: RMSNorm
    @ModuleInfo(key: "eh_proj") var ehProj: Linear
    @ModuleInfo(key: "layer") var layer: BailingV3DecoderLayer
    @ModuleInfo(key: "final_layernorm") var finalNorm: RMSNorm

    public init(_ args: BailingMoeV3Configuration) {
        let d = args.hiddenSize
        _eNorm.wrappedValue = RMSNorm(dimensions: d, eps: args.rmsNormEps)
        _hNorm.wrappedValue = RMSNorm(dimensions: d, eps: args.rmsNormEps)
        _ehProj.wrappedValue = Linear(2 * d, d, bias: false)
        _layer.wrappedValue = BailingV3DecoderLayer(args, layer: args.hiddenLayers)
        _finalNorm.wrappedValue = RMSNorm(dimensions: d, eps: args.rmsNormEps)
        super.init()
    }

    /// `hidden`: the trunk's final-normed hidden `[B, S, D]`; `tokenEmbed`: embeddings of
    /// the next tokens `[B, S, D]`; `cache`: the head's own KV cache. Returns the head's
    /// final-normed output `[B, S, D]`, ready for the shared lm_head.
    public func callAsFunction(hidden: MLXArray, tokenEmbed: MLXArray, cache: KVCache?) -> MLXArray {
        let x = ehProj(concatenated([eNorm(tokenEmbed), hNorm(hidden)], axis: -1))
        return finalNorm(layer(x, cache: cache))
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [KVCacheSimple()]
    }
}

// MARK: - Top-level model

public final class BailingMoeV3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel,
    CompiledDecodeReporting, MtpTarget, MtpDrafter
{
    public let vocabularySize: Int
    public let kvHeads: [Int]
    let configuration: BailingMoeV3Configuration

    public var compiledDecodeSegmentCount: Int { model.compiledDecodeSegmentCount }

    public func releaseCompiledDecode() { model.releaseCompiledDecode() }

    @ModuleInfo(key: "model") public var model: BailingMoeV3Inner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    /// NextN (MTP) head, present when the pack ships `model.layers.<hiddenLayers>.*`
    /// and the config declares `num_nextn_predict_layers`. Loaded with the model;
    /// evaluated only by the native MTP path.
    @ModuleInfo(key: "mtp") public var mtp: BailingV3MTPHead?

    public var loraLayers: [Module] { model.layers }

    public init(_ args: BailingMoeV3Configuration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = (0..<args.hiddenLayers).map { args.isLinear($0) ? 0 : 1 }
        _model.wrappedValue = BailingMoeV3Inner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
        if args.numNextnPredictLayers > 0 {
            _mtp.wrappedValue = BailingV3MTPHead(args)
        }
        super.init()
    }

    /// Normed trunk hidden `[B, S, D]` (the MTP head's input) and logits `[B, S, V]`.
    public func hiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (hidden: MLXArray, logits: MLXArray) {
        let h = model(tokens, cache: cache)
        if let lmHead { return (h, lmHead(h)) }
        return (h, model.wordEmbeddings.asLinear(h))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let h = model(inputs, cache: cache)
        if let lmHead { return lmHead(h) }
        return model.wordEmbeddings.asLinear(h)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        model.layers.map { $0.isLinear ? MambaCache() : KVCacheSimple() }
    }

    // MARK: - Native MTP (NextN head in the pack)

    public var nativeMtpAvailable: Bool { mtp != nil }

    /// Draft tokens per verify round plus the bonus token; 0 disables the head.
    /// `NOVAMLX_BAILINGV3_MTP_DEPTH` overrides the draft depth (default 1).
    public var mtpBlockSize: Int {
        guard mtp != nil else { return 0 }
        return max(1, Self.mtpDepth) + 1
    }

    nonisolated(unsafe) public static var mtpDepthOverrideForTesting: Int?

    public static var mtpDepth: Int {
        if let d = mtpDepthOverrideForTesting, d >= 1 { return min(d, 8) }
        if let v = ProcessInfo.processInfo.environment["NOVAMLX_BAILINGV3_MTP_DEPTH"], let d = Int(v), d >= 1 {
            return min(d, 8)
        }
        return 1
    }

    public func mtpEmbed(_ tokens: MLXArray) -> MLXArray {
        model.wordEmbeddings(tokens)
    }

    public func mtpLmHead(_ hidden: MLXArray) -> MLXArray {
        if let lmHead { return lmHead(hidden) }
        return model.wordEmbeddings.asLinear(hidden)
    }

    public func mtpHiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (
        hidden: MLXArray, logits: MLXArray
    ) {
        hiddenAndLogits(tokens, cache: cache)
    }

    public func bindMtp(
        embed: @escaping (MLXArray) -> MLXArray,
        lmHead: @escaping (MLXArray) -> MLXArray
    ) {}

    /// `hidden` is the trunk's final-normed hidden (or the head's own output when
    /// chaining drafts), `tokenEmbed` the embedding of the next token.
    public func mtpForward(tokenEmbed: MLXArray, hidden: MLXArray, cache: [KVCache]?) -> MLXArray {
        guard let mtp else { preconditionFailure("Ling NextN head weights missing") }
        return mtp(hidden: hidden, tokenEmbed: tokenEmbed, cache: cache?.first)
    }

    public func mtpNewCache(parameters: GenerateParameters?) -> [KVCache] {
        mtp?.newCache(parameters: parameters) ?? []
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let cfg = configuration
        var out = [String: MLXArray]()
        out.reserveCapacity(weights.count)
        let nextnPrefix = "model.layers.\(cfg.hiddenLayers)."
        let nextnHeadKeys: Set<String> = ["enorm", "hnorm", "eh_proj", "final_layernorm"]
        for (key, value) in weights {
            if key.hasPrefix("model.layers."),
               let idx = Int(key.dropFirst("model.layers.".count).prefix { $0.isNumber }),
               idx >= cfg.hiddenLayers
            {
                // The NextN (MTP) head lives at layer `hiddenLayers`; layers beyond
                // that (deeper MTP) are not loaded.
                guard idx == cfg.hiddenLayers, mtp != nil, key.hasPrefix(nextnPrefix) else { continue }
                let rest = String(key.dropFirst(nextnPrefix.count))
                let headKey = nextnHeadKeys.contains(rest.split(separator: ".").first.map(String.init) ?? "")
                    ? rest : "layer." + rest
                out["mtp." + headKey] = value
                continue
            }
            if key.hasPrefix("mtp.") || key.contains("rotary_emb.inv_freq") { continue }
            out[key] = value
        }
        if cfg.tieWordEmbeddings { out["lm_head.weight"] = nil }

        for l in 0..<cfg.hiddenLayers {
            let attn = "model.layers.\(l).attention"
            let mlp = "model.layers.\(l).mlp"
            if cfg.isLinear(l), let d = out.removeValue(forKey: "\(attn).dense.weight") {
                out["\(attn).o_proj.weight"] = d
                for s in ["scales", "biases"] {
                    if let v = out.removeValue(forKey: "\(attn).dense.\(s)") { out["\(attn).o_proj.\(s)"] = v }
                }
            }
            if var kvB = out.removeValue(forKey: "\(attn).kv_b_proj.weight") {
                if let scales = out.removeValue(forKey: "\(attn).kv_b_proj.scales") {
                    let biases = out.removeValue(forKey: "\(attn).kv_b_proj.biases")
                    // Packed uint32 width * 32 / bits == kv_lora_rank.
                    let bits = kvB.dim(-1) * 32 / cfg.kvLoraRank
                    let gs = cfg.kvLoraRank / scales.dim(-1)
                    kvB = MLX.dequantized(kvB, scales: scales, biases: biases, groupSize: gs, bits: bits, mode: .affine)
                }
                let r = kvB.reshaped(cfg.attentionHeads, cfg.qkNopeHeadDim + cfg.vHeadDim, -1)
                out["\(attn).embed_q.weight"] = MLX.contiguous(r[0..., ..<cfg.qkNopeHeadDim, 0...].swappedAxes(-1, -2))
                out["\(attn).unembed_out.weight"] = MLX.contiguous(r[0..., cfg.qkNopeHeadDim..., 0...])
            }
            if l >= cfg.firstKDenseReplace {
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    for suffix in ["weight", "scales", "biases"] {
                        let first = "\(mlp).experts.0.\(proj).\(suffix)"
                        guard out[first] != nil else { continue }
                        let parts = (0..<cfg.numExperts).compactMap {
                            out.removeValue(forKey: "\(mlp).experts.\($0).\(proj).\(suffix)")
                        }
                        out["\(mlp).switch_mlp.\(proj).\(suffix)"] = MLX.stacked(parts)
                    }
                }
            }
        }
        for (key, value) in out where key.contains("_conv1d.weight") && value.ndim == 3 && value.dim(-1) != 1 {
            out[key] = value.swappedAxes(1, 2)  // torch [C, 1, K] -> MLX [C, K, 1]
        }
        return out
    }

    public var castPredicate: ((String) -> Bool)? {
        { key in
            !(key.hasSuffix("expert_bias") || key.hasSuffix("A_log") || key.hasSuffix("dt_bias"))
        }
    }
}
