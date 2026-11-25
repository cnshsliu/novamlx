import Foundation
import MLX
import MLXNN
import MLXLMCommon
import MLXLLM

// Ling 3.x (Bailing MoE V3): KDA linear attention + gated MLA, 512-expert MoE.
// Port of mlx-lm `bailing_moe_v3` plus the trained per-layer SwiGLU clamp
// (`expert_swiglu_limit_list` / `share_expert_swiglu_limit_list`).
// Shares `model_type: bailing_hybrid` with Ling 2.x; see `isV3Config`.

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

private final class BailingV3KDA: Module {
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

    func callAsFunction(_ x: MLXArray, cache: MambaCache?) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let p = projectionSize
        let packed = cache?[0]
        let (q0, qNext) = causalConv(qConv, qProj(x), history: packed.map { $0[0..., 0..., 0..<p] })
        let (k0, kNext) = causalConv(kConv, kProj(x), history: packed.map { $0[0..., 0..., p..<(2 * p)] })
        let (v0, vNext) = causalConv(vConv, vProj(x), history: packed.map { $0[0..., 0..., (2 * p)..<(3 * p)] })
        let shape = [batch, length, numHeads, headDim]
        let (q, k) = bailingV3NormalizeQK(q0.reshaped(shape), k0.reshaped(shape), headDim: headDim)
        let v = v0.reshaped(shape)
        let (output, state) = bailingV3GatedDelta(
            q: q, k: k, v: v,
            a: fProj(x).reshaped(shape),
            b: bProj(x),
            aLog: aLog.reshaped([numHeads, 1]),
            dtBias: dtBias.reshaped([numHeads, headDim]),
            lowerBound: lowerBound,
            state: cache?[1])
        if let cache {
            cache[0] = concatenated([qNext, kNext, vNext], axis: -1)
            cache[1] = state
            cache.advance(length)
        }
        let gate = sigmoid(gProj(x).reshaped(shape).asType(.float32))
        let normed = oNorm(output)
        let gated = normed * gate.asType(normed.dtype)
        return oProj(gated.reshaped([batch, length, p]))
    }
}

// MARK: - MultiLinear (absorbed kv_b_proj)

private final class BailingV3MultiLinear: Module, Quantizable {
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

private final class BailingV3MLA: Module {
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

private final class BailingV3MLP: Module {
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

private final class BailingV3Gate: Module {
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

private final class BailingV3SwitchGLU: Module {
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

private final class BailingV3MoE: Module {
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

private final class BailingV3DecoderLayer: Module {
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
        let n2 = postAttentionLayerNorm(h)
        if let moe = mlp as? BailingV3MoE { return h + moe(n2) }
        return h + (mlp as! BailingV3MLP)(n2)
    }
}

public final class BailingMoeV3Inner: Module {
    @ModuleInfo(key: "word_embeddings") var wordEmbeddings: Embedding
    fileprivate let layers: [BailingV3DecoderLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ args: BailingMoeV3Configuration) {
        _wordEmbeddings.wrappedValue = Embedding(embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        layers = (0..<args.hiddenLayers).map { BailingV3DecoderLayer(args, layer: $0) }
        _norm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var h = wordEmbeddings(inputs)
        for (i, layer) in layers.enumerated() {
            h = layer(h, cache: cache?[i])
        }
        return norm(h)
    }
}

// MARK: - Top-level model

public final class BailingMoeV3Model: Module, LLMModel, KVCacheDimensionProvider, LoRAModel {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    let configuration: BailingMoeV3Configuration

    @ModuleInfo(key: "model") public var model: BailingMoeV3Inner
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public var loraLayers: [Module] { model.layers }

    public init(_ args: BailingMoeV3Configuration) {
        configuration = args
        vocabularySize = args.vocabularySize
        kvHeads = (0..<args.hiddenLayers).map { args.isLinear($0) ? 0 : 1 }
        _model.wrappedValue = BailingMoeV3Inner(args)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
        super.init()
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let h = model(inputs, cache: cache)
        if let lmHead { return lmHead(h) }
        return model.wordEmbeddings.asLinear(h)
    }

    public func newCache(parameters: GenerateParameters?) throws -> [KVCache] {
        model.layers.map { $0.isLinear ? MambaCache() : KVCacheSimple() }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let cfg = configuration
        var out = [String: MLXArray]()
        out.reserveCapacity(weights.count)
        for (key, value) in weights {
            if key.hasPrefix("model.layers."),
               let idx = Int(key.dropFirst("model.layers.".count).prefix { $0.isNumber }),
               idx >= cfg.hiddenLayers {
                continue  // MTP / NextN head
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
