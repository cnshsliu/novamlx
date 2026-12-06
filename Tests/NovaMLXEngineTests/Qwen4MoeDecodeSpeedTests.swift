import Foundation
import MLX
import MLXLLM
import MLXNN
import MLXLMCommon
import Testing

@testable import NovaMLXEngine

/// Manual decode probe for Qwen4-35B-A3B (qwen4_moe on the Qwen4Exp port). Prints
/// `Q4-DECODE` lines: per-step wall time for the model forward + argmax, with
/// graph-build time and eval time split. Opt-in (NOVA_Q4_DECODE=1, loads ~20 GB);
/// returns when the weights are absent. Test builds are Debug by default, which
/// is CPU-bound on graph building; measure in Release:
///
/// ```bash
/// swift build -c release --build-tests -Xswiftc -enable-testing
/// cp dist/NovaMLX.app/Contents/MacOS/mlx.metallib \
///   .build/out/Products/Release/NovaMLXEngineTests.xctest/Contents/MacOS/
/// NOVA_Q4_DECODE=1 swift test -c release --skip-build --filter Qwen4MoeDecodeSpeedTests
/// # NOVA_Q4_ITER=1: time the server's TokenIterator instead; NOVA_Q4_PAD=<n>: longer prompt
/// rm .build/out/Products/Release/NovaMLXEngineTests.xctest/Contents/MacOS/mlx.metallib
/// ```
@Suite("Qwen4-35B-A3B decode speed")
struct Qwen4MoeDecodeSpeedTests {
    static var dir: URL? {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_DECODE"] == "1" else { return nil }
        let path = ProcessInfo.processInfo.environment["NOVA_Q4_MODEL"]
            ?? "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text"
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) ? url : nil
    }

    @Test("prints Q4-DECODE tok/s")
    func decode() async throws {
        guard let dir = Self.dir else { print("Q4-DECODE-SKIP: no weights"); return }
        await CustomModelRegistration.ensureRegistered()
        MLXEngine.ensureChatTemplate(
            modelDir: MLXEngine.tokenizerDirectory(for: dir), modelId: dir.lastPathComponent,
            family: .qwen, architecture: "Qwen4MoeForConditionalGeneration")
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": String(
                repeating: "The lighthouse stood on the cliff above the grey sea. ",
                count: Int(ProcessInfo.processInfo.environment["NOVA_Q4_PAD"] ?? "") ?? 0)
                + "Write a long story about a lighthouse keeper."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let steps = Int(ProcessInfo.processInfo.environment["NOVA_Q4_STEPS"] ?? "") ?? 64
        let report = try await container.perform { context -> String in
            let model = context.model
            let caches = try model.newCache(parameters: nil)
            if ProcessInfo.processInfo.environment["NOVA_Q4_DOT"] == "1" {
                // Op histogram of one decode step (compare with mlx-lm export_to_dot).
                var l = model(MLXArray(ids.map { Int32($0) }).reshaped(1, -1), cache: caches)
                var t = argMax(l[0..., -1, 0...], axis: -1)
                eval(t)
                l = model(t.reshaped(1, 1), cache: caches)
                t = argMax(l[0..., -1, 0...], axis: -1)
                let dot = exportToDot([t])
                var counts: [String: Int] = [:]
                let re = try! NSRegularExpression(pattern: #"label ?= ?"([A-Za-z_]+)"#)
                for m in re.matches(in: dot, range: NSRange(dot.startIndex..., in: dot)) {
                    counts[String(dot[Range(m.range(at: 1), in: dot)!]), default: 0] += 1
                }
                let top = counts.sorted { $0.value > $1.value }.prefix(45).map { "\($0.key)=\($0.value)" }
                return "Q4-DOT total=\(counts.values.reduce(0, +)) " + top.joined(separator: " ")
            }
            if ProcessInfo.processInfo.environment["NOVA_Q4_ITER"] == "1" {
                // Same loop the server runs (TokenIterator), greedy, server kv settings.
                var params = GenerateParameters(
                    maxTokens: steps + 8, kvBits: 4, quantizedKVStart: 32768, temperature: 0)
                params.prefill.stepSize = 32768
                var it = try TokenIterator(
                    prompt: MLXArray(ids.map { Int32($0) }), model: model, cache: caches,
                    parameters: params)
                for _ in 0 ..< 8 { _ = it.next() }
                let t0 = Date()
                for _ in 0 ..< steps { _ = it.next() }
                let dt = Date().timeIntervalSince(t0)
                return "Q4-ITER steps=\(steps) tok/s=" + String(format: "%.1f", Double(steps) / dt)
            }
            var logits = model(MLXArray(ids.map { Int32($0) }).reshaped(1, -1), cache: caches)
            var token = argMax(logits[0..., -1, 0...], axis: -1)
            eval(token)
            for _ in 0 ..< 4 {
                logits = model(token.reshaped(1, 1), cache: caches)
                token = argMax(logits[0..., -1, 0...], axis: -1)
                eval(token)
            }
            var build = 0.0, total = 0.0
            var generated = [Int]()
            for _ in 0 ..< steps {
                let t0 = Date()
                logits = model(token.reshaped(1, 1), cache: caches)
                token = argMax(logits[0..., -1, 0...], axis: -1)
                let t1 = Date()
                eval(token)
                let t2 = Date()
                generated.append(token.item(Int.self))
                build += t1.timeIntervalSince(t0)
                total += t2.timeIntervalSince(t0)
            }
            let ms = { (s: Double) in String(format: "%.2f", s / Double(steps) * 1000) }
            return "Q4-DECODE prompt=\(ids.count) steps=\(steps) tok/s="
                + String(format: "%.1f", Double(steps) / total)
                + " step_ms=\(ms(total)) build_ms=\(ms(build)) eval_ms=\(ms(total - build))"
                + " logits=\(logits.dtype)"
                + " text=" + context.tokenizer.decode(tokenIds: generated).debugDescription
        }
        print(report)
    }
}

/// Kernel micro-benchmark mirroring /tmp/q4_micro.py, to compare the vendored MLX
/// build against the Python wheel. Enabled with NOVA_Q4_MICRO=1.
@Suite("Qwen4 kernel micro bench")
struct Qwen4KernelMicroBench {
    @Test("prints Q4-MICRO")
    func micro() {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_MICRO"] == "1" else { return }
        func bench(_ name: String, _ f: () -> MLXArray) {
            let n = 400
            for _ in 0 ..< 10 { eval(f()) }
            var t = Date()
            for _ in 0 ..< n { eval(f()) }
            let s = Date().timeIntervalSince(t) / Double(n) * 1e6
            t = Date()
            let outs = (0 ..< n).map { _ in f() }
            eval(outs)
            let a = Date().timeIntervalSince(t) / Double(n) * 1e6
            print(String(format: "Q4-MICRO %@ sync_us=%.1f async_us=%.1f", name, s, a))
        }
        let x = MLXRandom.normal([1, 1, 8192]).asType(.bfloat16)
        let (w, sc, b) = quantized(MLXRandom.normal([8192, 256]).asType(.bfloat16), groupSize: 64, bits: 4)
        let (w2, sc2, b2) = quantized(MLXRandom.normal([256, 8192]).asType(.bfloat16), groupSize: 64, bits: 4)
        let x2 = MLXRandom.normal([1, 1, 256]).asType(.bfloat16)
        bench("qmm_up") { quantizedMatmul(x2, w, scales: sc, biases: b, transpose: true, groupSize: 64, bits: 4) }
        bench("qmm_down") { quantizedMatmul(x, w2, scales: sc2, biases: b2, transpose: true, groupSize: 64, bits: 4) }
        bench("add") { x + 1 }
        bench("chain20") { (0 ..< 20).reduce(x) { a, _ in sigmoid(a) } }
    }
}

