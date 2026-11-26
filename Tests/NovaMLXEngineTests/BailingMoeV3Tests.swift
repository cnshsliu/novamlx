import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import NovaMLXEngine

/// Ling 3.x parity against mlx-lm `bailing_moe_v3` (+ SwiGLU clamp).
/// Fixture: `python make_ref.py $BAILING_V3_FIXTURE` (see Scripts/bailing-v3-ref.py).
@Suite("Bailing MoE V3 (Ling 3.x)", .serialized)
struct BailingMoeV3Tests {
    @Test("V3 detection keeps Ling 2.x on BailingHybrid")
    func detectsV3() {
        let v3 = #"{"model_type":"bailing_hybrid","architectures":["BailingMoeV3ForCausalLM"]}"#
        let v2 = #"{"model_type":"bailing_hybrid","architectures":["BailingMoeV2_5ForCausalLM"]}"#
        #expect(BailingMoeV3Configuration.isV3Config(Data(v3.utf8)))
        #expect(!BailingMoeV3Configuration.isV3Config(Data(v2.utf8)))
    }

    @Test("Logits match mlx-lm reference (prefill + 3 decode steps)")
    func matchesReference() throws {
        guard let dir = ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] else { return }
        let url = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data)
        let model = BailingMoeV3Model(config)
        let raw = try MLX.loadArrays(url: url.appendingPathComponent("model.safetensors"))
        let weights = model.sanitize(weights: raw)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        let ref = try MLX.loadArrays(url: url.appendingPathComponent("ref.safetensors"))
        let tokens = ref["tokens"]!
        let expected = ref["logits"]!

        let cache = try model.newCache(parameters: nil)
        var outs = [model(tokens[0..<7].reshaped(1, 7), cache: cache)[0]]
        for i in 7..<10 {
            outs.append(model(tokens[i..<(i + 1)].reshaped(1, 1), cache: cache)[0])
        }
        let got = MLX.concatenated(outs, axis: 0)
        let diff = MLX.abs(got - expected).max().item(Float.self)
        let scale = MLX.abs(expected).max().item(Float.self)
        print("bailing v3 max |diff| = \(diff) (ref max \(scale))")
        #expect(diff < 2e-3 * max(1, scale))
        #expect(MLX.argMax(got, axis: -1).asArray(Int32.self)
            == MLX.argMax(expected, axis: -1).asArray(Int32.self))
    }
}

/// Manual real-weight smoke test:
/// `NOVA_LING3_MODEL=/Volumes/WD/nova-models/teejer/Ling-3.2-air-mlx ./build.sh test --filter BailingMoeV3RealTests`
@Suite("Ling 3.x real weights")
struct BailingMoeV3RealTests {
    @Test("greedy chat produces text")
    func greedyChat() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let t0 = Date()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        print("LING3-LOAD \(Date().timeIntervalSince(t0))s")
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "What is the capital of France? Answer in one short sentence."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let result = try await container.perform { context -> ([Int], Double, Double) in
            #expect(context.model is BailingMoeV3Model)
            let caches = try context.model.newCache(parameters: nil)
            let p0 = Date()
            var logits = context.model(MLXArray(ids.map { Int32($0) }).reshaped(1, -1), cache: caches)
            var next = argMax(logits[0, -1]).item(Int.self)
            let prefill = Date().timeIntervalSince(p0)
            var out = [next]
            let d0 = Date()
            for _ in 0..<40 {
                logits = context.model(MLXArray(Int32(next)).reshaped(1, 1), cache: caches)
                next = argMax(logits[0, -1]).item(Int.self)
                out.append(next)
                if next == 156895 || next == 156892 { break }
            }
            return (out, prefill, Double(out.count - 1) / Date().timeIntervalSince(d0))
        }
        let text = tokenizer.decode(tokenIds: result.0)
        print("LING3-PROMPT \(ids.count) tokens, prefill \(result.1)s, decode \(result.2) tok/s")
        print("LING3-OUT: \(text)")
        #expect(text.lowercased().contains("paris"))
    }
}
