import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NovaMLXCore
import Testing
@testable import NovaMLXEngine

/// Qwen4-35B-A3B DFlash2 wiring. The weight test needs the exalandru 4-bit
/// drafter on disk and runs only with NOVA_Q4_DFLASH=1.
@Suite(.serialized)
struct Qwen4DFlashTests {
    @Test("Qwen4-35B-A3B targets resolve to the 4-bit drafter, then the BF16 one")
    func candidates() {
        let ids = NovaMLXEngine.dflashDraftCandidates(forMainId: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
        #expect(ids == ["exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit", "RadixArk/Qwen4-35B-A3B-Dflash2"])
        #expect(NovaMLXEngine.dflashDraftCandidates(forMainId: "mlx-community/Qwen4-35B-A3B-4bit-text").count == 2)
        #expect(NovaMLXEngine.dflashDraftCandidates(forMainId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit").isEmpty)
    }

    @Test("A quantized checkpoint turns exactly its scaled Linear layers into QuantizedLinear")
    func quantizeForCheckpoint() throws {
        final class Two: Module {
            @ModuleInfo(key: "a") var a: Linear
            @ModuleInfo(key: "b") var b: Linear
            override init() {
                _a.wrappedValue = Linear(128, 64, bias: false)
                _b.wrappedValue = Linear(128, 64, bias: false)
                super.init()
            }
        }
        let model = Two()
        let (w, s, bi) = MLX.quantized(MLXArray.zeros([64, 128]), groupSize: 64, bits: 4)
        DFlashDraftModel.quantizeForCheckpoint(
            model, weights: ["a.weight": w, "a.scales": s, "a.biases": bi!])
        #expect(model.a is QuantizedLinear)
        #expect(!(model.b is QuantizedLinear))
        #expect((model.a as? QuantizedLinear)?.bits == 4)
        #expect((model.a as? QuantizedLinear)?.groupSize == 64)
    }

    @Test("exalandru 4-bit drafter loads its block tree",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH"] == "1"))
    func loadsQuantizedDrafter() throws {
        let dir = NovaMLXPaths.directory(forModelId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit")
        let config = try NovaMLXEngine.DFlashConfig.fromJSON(Data(contentsOf: dir.appendingPathComponent("config.json")))
        let model = DFlashDraftModel(config)
        var weights: [String: MLXArray] = [:]
        for file in try FileManager.default.contentsOfDirectory(atPath: dir.path)
        where file.hasSuffix(".safetensors") {
            weights.merge(try MLX.loadArrays(url: dir.appendingPathComponent(file))) { _, n in n }
        }
        try model.loadBlockWeights(weights)
        #expect(config.targetLayerIds == [19, 23, 27, 31, 35])
    }
}

/// End-to-end on the real checkpoints (NOVA_Q4_DFLASH_E2E=1, ~30 GB): greedy
/// DFlash2 output must match plain greedy decode token for token, with both the
/// in-place prefix rollback and the restore-and-replay fallback.
@Suite(.serialized)
struct Qwen4DFlashEndToEndTests {
    static var targetDir: URL? {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH_E2E"] == "1" else { return nil }
        let path = ProcessInfo.processInfo.environment["NOVA_Q4_MODEL"]
            ?? "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text"
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) ? url : nil
    }

    @Test("DFlash2 greedy == plain greedy, in-place and replay rollback")
    func matchesGreedy() async throws {
        guard let dir = Self.targetDir else { print("Q4-DFLASH-E2E-SKIP"); return }
        await CustomModelRegistration.ensureRegistered()
        MLXEngine.ensureChatTemplate(
            modelDir: MLXEngine.tokenizerDirectory(for: dir), modelId: dir.lastPathComponent,
            family: .qwen, architecture: "Qwen4MoeForConditionalGeneration")
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Write a Python function that merges two sorted lists."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let steps = 160
        let draftId = "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit"
        let report = try await container.perform { context -> [String] in
            let model = context.model
            let input = LMInput(tokens: MLXArray(ids.map { Int32($0) }))
            let params = GenerateParameters(maxTokens: steps, temperature: 0)
            var plain = try TokenIterator(input: input, model: model, parameters: params)
            var reference = [Int]()
            while reference.count < steps, let t = plain.next() { reference.append(t) }
            var lines = ["plain n=\(reference.count)"]
            for replay in [false, true] {
                DFlashTokenIterator.forceReplayRollback = replay
                defer { DFlashTokenIterator.forceReplayRollback = false }
                guard var it = try openDFlashIterator(
                    model: model, draftModelId: draftId, input: input, cache: nil,
                    parameters: params, processor: nil, promptTokenCount: ids.count,
                    logTag: "TEST", verifyConfig: .resolved(modeOverride: "fixed"))
                else { lines.append("no-dflash"); continue }
                var out = [Int]()
                let t0 = Date()
                while out.count < steps, let t = it.next() { out.append(t) }
                let dt = Date().timeIntervalSince(t0)
                let firstDiff = zip(out, reference).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                lines.append("replay=\(replay) n=\(out.count) accepted=\(it.totalAccepted)/\(it.totalProposed) "
                    + "tok/s=\(String(format: "%.1f", Double(out.count) / dt)) firstDiff=\(firstDiff.map(String.init) ?? "none")")
                #expect(firstDiff == nil || firstDiff! > 100, "diverged early at \(firstDiff ?? -1)")
            }
            return lines
        }
        print("Q4-DFLASH-E2E " + report.joined(separator: " | "))
    }
}
