import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXLLM
@testable import NovaMLXEngine

/// Manual cost probe for the per-token engine path (release build):
/// `NOVA_LING3_MODEL=<pack> swift test -c release --filter decodeCostProbe`
@Suite("Ling 3.x per-token engine cost probe", .serialized)
struct BailingMoeV3DecodeCostProbe {
    @Test("tokenizer decode and stop-string scan cost per token")
    func decodeCost() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Count from 1 to 300, one number per line."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let tail = Array(ids.prefix(8))
        // warm
        for _ in 0..<50 { _ = tokenizer.decode(tokenIds: tail) }
        let reps = 400
        var t0 = DispatchTime.now()
        for _ in 0..<reps { _ = tokenizer.decode(tokenIds: tail) }
        let perDecode = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 / Double(reps)
        let text = tokenizer.decode(tokenIds: Array(ids.prefix(200)))
        let patterns = ["</role>", "<role>", "<|/endoftext|>", "<|role_end|>", "\n\nuser\n", "\n\nmodel\n", "\n\nassistant\n"]
        t0 = DispatchTime.now()
        var hits = 0
        for _ in 0..<reps {
            let scan = String(text.suffix(512))
            for p in patterns where scan.contains(p) { hits += 1 }
        }
        let perScan = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 / Double(reps)
        // single-token decode (what an incremental detokenizer would pay)
        t0 = DispatchTime.now()
        for _ in 0..<reps { _ = tokenizer.decode(tokenIds: [tail[0]]) }
        let perOne = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 / Double(reps)
        // .item() on a 157k-row logits argmax: the sampling sync cost
        let logits = MLXRandom.normal([1, 1, 157184])
        eval(logits)
        t0 = DispatchTime.now()
        for _ in 0..<100 { _ = MLX.argMax(logits[0, -1]).item(Int32.self) }
        let perItem = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 / 100
        print(String(format: "LING3-COST decode(8 ids) %.2f ms, decode(1 id) %.2f ms, suffix(512)+7 patterns scan %.3f ms (hits %d), argmax(157k).item() %.2f ms",
                     perDecode, perOne, perScan, hits, perItem))
    }

    @Test("full step with lm_head and categorical sampling vs the inner model")
    func fullStepCost() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Count from 1 to 300, one number per line."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        _ = try await container.perform { context -> [String] in
            let model = context.model as! BailingMoeV3Model
            let prompt = MLXArray(ids.map { Int32($0) }).reshaped(1, -1)
            let cache = try model.newCache(parameters: nil)
            var logits = model(prompt, cache: cache)
            eval(logits)
            var token = argMax(logits[0, -1]).item(Int32.self)
            let sampler = CategoricalSampler(temperature: 1.0)
            func timed(_ body: () -> MLXArray) -> Double {
                let t0 = DispatchTime.now()
                let out = body()
                eval(out)
                return Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            }
            var inner = [Double](), full = [Double](), sample = [Double]()
            for _ in 0..<32 {
                let x = MLXArray(Int32(token)).reshaped(1, 1)
                inner.append(timed { model.model.forward(x, cache: cache, useCompiledDecode: true)[0, -1] })
                logits = model(x, cache: cache)
                full.append(timed { logits[0, -1] })
                var l = logits[0, -1]
                sample.append(timed { sampler.sample(logits: l) })
                l = logits[0, -1]
                token = sampler.sample(logits: l).item(Int32.self)
            }
            func med(_ v: [Double]) -> Double { let s = v.sorted(); return s[s.count / 2] }
            let line = String(format: "LING3-COST inner (compiled, no lm_head) %.2f ms | full model incl. lm_head %.2f ms | categorical sampler (temp 1) %.2f ms | argmax-item %.2f ms",
                              med(inner), med(full), med(sample), 0.0)
            print(line)
            return [line]
        }
    }
}
