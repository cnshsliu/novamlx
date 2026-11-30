import Foundation
import Testing
import MLX
import MLXLLM
import MLXNN
import MLXRandom
@testable import NovaMLXEngine

/// The ported oMLX KDA prefill kernels (BailingV3KDAKernels) against the stock
/// elementwise path on the same weights: prefill chunks with and without prior
/// conv/recurrent state, in both recurrence variants.
@Suite("Ling 3.x KDA prefill kernels", .serialized)
struct BailingV3KDAKernelsTests {
    private static func model() throws -> BailingMoeV3Model {
        // Three layers, MLA in the last one, so layers 0 and 1 are KDA with
        // 128-wide heads: the shape the ported kernels cover.
        let cfg: [String: Any] = [
            "model_type": "bailing_hybrid", "vocab_size": 101, "hidden_size": 256,
            "intermediate_size": 384, "moe_intermediate_size": 128,
            "moe_shared_expert_intermediate_size": 64, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 2, "num_experts": 4,
            "num_experts_per_tok": 2, "num_shared_experts": 1, "first_k_dense_replace": 3,
            "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5,
            "layer_group_size": 3, "head_dim": 128, "q_lora_rank": NSNull(),
            "kv_lora_rank": 64, "qk_nope_head_dim": 32, "qk_rope_head_dim": 16,
            "v_head_dim": 32, "short_conv_kernel_size": 4, "kda_lower_bound": -5.0,
            "kda_safe_gate": true, "no_kda_lora": true, "rms_norm_eps": 1e-06,
            "rope_theta": 6000000.0, "max_position_embeddings": 4096, "rope_interleave": true,
            "tie_word_embeddings": false,
        ]
        let config = try JSONDecoder.json5().decode(
            BailingMoeV3Configuration.self, from: JSONSerialization.data(withJSONObject: cfg))
        let model = BailingMoeV3Model(config)
        let predicate = model.castPredicate ?? { _ in true }
        var half = [String: MLXArray]()
        for (key, value) in model.parameters().flattened() {
            // Initialized weights are uniform in [-0.5, 0.5): keep them there,
            // cast like a real load (norms/gates stay fp32 where the model wants it).
            half[key] = predicate(key) ? value.asType(.bfloat16) : value.asType(.float32)
        }
        try model.update(
            parameters: ModuleParameters.unflattened(model.sanitize(weights: half)), verify: [.all])
        eval(model.parameters().flattened().map { $0.1 })
        return model
    }

    /// One KDA layer's forward through the stock path and the fused path.
    private func compare(_ label: String, length: Int, chunks: Int) throws {
        let model = try Self.model()
        let kda = (model.model.layers[0].attention as! BailingV3KDA)
        var conv: MLXArray? = nil
        var rec: MLXArray? = nil
        MLXRandom.seed(7)
        for chunk in 0..<chunks {
            let x = MLXRandom.normal([1, length, 256]).asType(.bfloat16)
            BailingV3KDAKernels.fusedDisabledForTesting = true
            let stock = kda.forward(input: x, convState: conv, recState: rec)
            BailingV3KDAKernels.fusedDisabledForTesting = false
            let fused = kda.forward(input: x, convState: conv, recState: rec)
            eval([stock.0, stock.1, stock.2, fused.0, fused.1, fused.2])
            let outDiff = MLX.abs(stock.0.asType(.float32) - fused.0.asType(.float32)).max().item(Float.self)
            let outScale = MLX.abs(stock.0.asType(.float32)).max().item(Float.self)
            let convDiff = MLX.abs(stock.1.asType(.float32) - fused.1.asType(.float32)).max().item(Float.self)
            let recDiff = MLX.abs(stock.2 - fused.2).max().item(Float.self)
            let recScale = MLX.abs(stock.2).max().item(Float.self)
            print(
                "KDA-PREFILL \(label) chunk \(chunk) len \(length): out |diff| \(outDiff) / \(outScale), conv |diff| \(convDiff), state |diff| \(recDiff) / \(recScale)"
            )
            #expect(convDiff == 0, "conv history must be identical")
            #expect(outDiff <= 0.05 * max(1, outScale), "output within bf16 noise")
            #expect(recDiff <= 0.02 * max(1, recScale), "recurrent state within fp32/bf16 noise")
            conv = stock.1
            rec = stock.2
        }
    }

    /// Manual: `NOVA_LING3_MODEL=<pack> swift test -c release --filter kdaPrefillTiming`.
    /// Full-model prefill of 2048 tokens on the real weights, stock vs fused KDA.
    @Test("KDA prefill on the real weights: stock vs fused")
    func kdaPrefillTiming() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let paragraph = String(
            repeating: "The lighthouse keeper counted every step of the spiral staircase and wrote "
                + "the number in her logbook before the fog rolled in. A quiet harbour at dawn: "
                + "fishing boats returned with nets full of silver herring. ", count: 120)
        let ids = Array(try tokenizer.encode(text: paragraph).prefix(2048))
        try await container.perform { context in
            let model = context.model as! BailingMoeV3Model
            let input = MLXArray(ids).reshaped([1, ids.count])
            func run(_ label: String, fused: Bool, variant: BailingV3KDAKernels.Recurrence) {
                BailingV3KDAKernels.fusedDisabledForTesting = !fused
                BailingV3KDAKernels.recurrence = variant
                var times: [Double] = []
                for i in 0..<4 {
                    let cache = try! model.newCache(parameters: nil)
                    let t0 = DispatchTime.now()
                    eval(model(input, cache: cache))
                    if i > 0 { times.append(Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6) }
                }
                times.sort()
                print(
                    String(
                        format: "KDA-PREFILL-TIMING %@ median %.0f ms over 3 runs of %d tokens (%.0f tok/s whole model)",
                        (label as NSString).padding(toLength: 20, withPad: " ", startingAt: 0), times[1], ids.count,
                        Double(ids.count) / (times[1] / 1000)))
            }
            run("stock", fused: false, variant: .stock)
            run("fused blocked", fused: true, variant: .blocked)
            run("fused per-core", fused: true, variant: .perCore)
            run("stock again", fused: false, variant: .stock)

            // One KDA layer alone (35 of the 42 layers are KDA): the kernel's own A/B.
            let kda = (model.model.layers[0].attention as! BailingV3KDA)
            MLXRandom.seed(3)
            func layer(_ label: String, x: MLXArray, fused: Bool, variant: BailingV3KDAKernels.Recurrence) {
                BailingV3KDAKernels.fusedDisabledForTesting = !fused
                BailingV3KDAKernels.recurrence = variant
                var times: [Double] = []
                for i in 0..<5 {
                    let t0 = DispatchTime.now()
                    let out = kda.forward(input: x, convState: nil, recState: nil)
                    eval([out.0, out.1, out.2])
                    if i > 0 { times.append(Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6) }
                }
                times.sort()
                print(String(format: "KDA-LAYER-TIMING %@ median %.2f ms", (label as NSString).padding(toLength: 26, withPad: " ", startingAt: 0), times[1]))
            }
            for length in [2048, 8192] {
                let x = MLXRandom.normal([1, length, model.model.layers[0].inputLayerNorm.weight.dim(0)])
                    .asType(.bfloat16)
                layer("stock (\(length))", x: x, fused: false, variant: .stock)
                layer("fused blocked (\(length))", x: x, fused: true, variant: .blocked)
                layer("fused per-core (\(length))", x: x, fused: true, variant: .perCore)
                layer("stock again (\(length))", x: x, fused: false, variant: .stock)
            }
        }
    }

    @Test("fused prefill matches the stock KDA path")
    func fusedMatchesStock() throws {
        BailingV3KDAKernels.fusedDisabledForTesting = false
        let saved = BailingV3KDAKernels.recurrence
        defer { BailingV3KDAKernels.recurrence = saved }
        for variant in [BailingV3KDAKernels.Recurrence.blocked, .perCore] {
            BailingV3KDAKernels.recurrence = variant
            try compare("\(variant.rawValue) fresh", length: 64, chunks: 1)
            try compare("\(variant.rawValue) continuation", length: 96, chunks: 3)
            try compare("\(variant.rawValue) odd tail", length: 37, chunks: 2)
        }
    }
}
