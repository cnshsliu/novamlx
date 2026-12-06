import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import NovaMLXEngine

/// Qwen4-35B-A3B native MTP probe (official `Qwen/Qwen4-35B-A3B-FP8`, `mtp.*` head).
/// Opt-in (NOVA_Q4_MTP=1, ~45 GB). Runs plain greedy decode and
/// `Qwen4MtpTokenIterator` at depths 1...3 over the same prompt, checks that the
/// token streams agree, and prints `Q4-MTP` lines with tok/s and acceptance.
/// Measure in Release (see Qwen4MoeDecodeSpeedTests for the metallib step).
@Suite("Qwen4-35B-A3B native MTP", .serialized)
struct Qwen4MtpDecodeTests {
    static var dir: URL? {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_MTP"] == "1" else { return nil }
        let path = ProcessInfo.processInfo.environment["NOVA_Q4_MODEL"]
            ?? "/Volumes/Samsung768/Models/Qwen/Qwen4-35B-A3B-FP8"
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) ? url : nil
    }

    @Test("MTP matches plain greedy and prints Q4-MTP")
    func mtpMatchesGreedy() async throws {
        guard let dir = Self.dir else { print("Q4-MTP-SKIP"); return }
        await CustomModelRegistration.ensureRegistered()
        MLXEngine.ensureChatTemplate(
            modelDir: MLXEngine.tokenizerDirectory(for: dir), modelId: dir.lastPathComponent,
            family: .qwen, architecture: "Qwen4MoeForConditionalGeneration")
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let prompts = [
            "Write a Python function that merges two sorted lists, with a docstring and tests.",
            "Write a long story about a lighthouse keeper.",
        ]
        let steps = Int(ProcessInfo.processInfo.environment["NOVA_Q4_STEPS"] ?? "") ?? 200
        for prompt in prompts {
            let ids = try tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": prompt]],
                tools: nil, additionalContext: ["enable_thinking": false])
            let lines = try await container.perform { context -> [String] in
                guard let model = context.model as? Qwen4MtpTokenIterator.Model else {
                    return ["Q4-MTP no MtpTarget/MtpDrafter: \(type(of: context.model))"]
                }
                var out = ["Q4-MTP prompt=\(ids.count) mtpBlockSize=\(model.mtpBlockSize)"]
                let input = LMInput(tokens: MLXArray(ids.map { Int32($0) }))
                let params = GenerateParameters(maxTokens: steps, temperature: 0)
                func timed(_ it: inout some TokenIteratorProtocol) -> ([Int], Double) {
                    var toks = [Int]()
                    _ = it.next().map { toks.append($0) }
                    let t0 = Date()
                    while toks.count < steps, let t = it.next() { toks.append(t) }
                    return (toks, Double(toks.count - 1) / Date().timeIntervalSince(t0))
                }
                if ProcessInfo.processInfo.environment["NOVA_Q4_BLOCKCHECK"] == "1" {
                    // Block forward of [a, b] against a then b, from the same prefill.
                    let promptIds = MLXArray(ids.map { Int32($0) }).reshaped(1, -1)
                    let c1 = try model.newCache(parameters: nil)
                    let pre = model(promptIds, cache: c1)
                    let a = argMax(pre[0..., -1, 0...], axis: -1).reshaped(1, 1)
                    eval(a, c1.flatMap { $0.innerState() })
                    let c2 = c1.map { $0.copy() }
                    let la = model(a, cache: c1)
                    let b = argMax(la[0..., -1, 0...], axis: -1).reshaped(1, 1)
                    let lb = model(b, cache: c1)
                    let blk = model(concatenated([a, b], axis: 1), cache: c2)
                    let d0 = abs(blk[0..., 0, 0...].asType(.float32) - la[0..., 0, 0...].asType(.float32)).max()
                    let d1 = abs(blk[0..., 1, 0...].asType(.float32) - lb[0..., 0, 0...].asType(.float32)).max()
                    let am = argMax(blk[0..., 1, 0...], axis: -1).item(Int32.self)
                    let sm = argMax(lb[0..., 0, 0...], axis: -1).item(Int32.self)
                    out.append("Q4-MTP blockcheck d0=\(d0.item(Float.self)) d1=\(d1.item(Float.self)) argmax block=\(am) seq=\(sm)")
                }
                // Warm-up: page in the mmap'd PLE tables and compile kernels.
                var warm = try TokenIterator(input: input, model: model, cache: nil, parameters: params)
                _ = timed(&warm)
                var plain = try TokenIterator(
                    input: input, model: model, cache: nil, parameters: params)
                let (ref, refTps) = timed(&plain)
                out.append("Q4-MTP plain tok/s=" + String(format: "%.1f", refTps))
                for depth in 1 ... 3 {
                    var it = try Qwen4MtpTokenIterator(
                        input: input, model: model, cache: nil, processor: nil,
                        parameters: params, maxTokens: steps, depth: depth)
                    let (toks, tps) = timed(&it)
                    let tel = it.speculativeDecodingTelemetry
                    let agree = zip(toks, ref).prefix { $0 == $1 }.count
                    if depth == 1, agree < toks.count {
                        let lo = Swift.max(0, agree - 2)
                        let hi = Swift.min(agree + 4, toks.count, ref.count)
                        out.append("Q4-MTP diverge@\(agree) mtp=\(Array(toks[lo ..< hi])) ref=\(Array(ref[lo ..< hi]))")
                        // Top-2 gap at the divergence: plain decode over prompt + agreed prefix.
                        let c = try model.newCache(parameters: nil)
                        var l = model(MLXArray(ids.map { Int32($0) }).reshaped(1, -1), cache: c)
                        for t in ref.prefix(agree) { l = model(MLXArray([Int32(t)]).reshaped(1, 1), cache: c) }
                        let row = l[0, -1, 0...].asType(.float32)
                        let mtpLogit = row[toks[agree]].item(Float.self)
                        let refLogit = row[ref[agree]].item(Float.self)
                        out.append("Q4-MTP gap ref-mtp=" + String(format: "%.3f", refLogit - mtpLogit))
                    }
                    let rate = tel.map { Double($0.acceptedDraftTokenCount) / Double(max($0.draftTokenCount, 1)) } ?? 0
                    out.append(
                        "Q4-MTP depth=\(depth) tok/s=" + String(format: "%.1f", tps)
                            + " accept=" + String(format: "%.0f%%", rate * 100)
                            + " tokens/round=" + String(format: "%.2f", Double(toks.count) / Double(max(tel?.roundCount ?? 1, 1)))
                            + " agree=\(agree)/\(min(toks.count, ref.count))")
                    if depth == 1 {
                        out.append("Q4-MTP text=" + context.tokenizer.decode(tokenIds: Array(toks.prefix(60))).debugDescription)
                    }
                }
                var plainAfter = try TokenIterator(
                    input: input, model: model, cache: nil, parameters: params)
                out.append("Q4-MTP plain-after tok/s=" + String(format: "%.1f", timed(&plainAfter).1))
                return out
            }
            lines.forEach { print($0) }
        }
    }
}
