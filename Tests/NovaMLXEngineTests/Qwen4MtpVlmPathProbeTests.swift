import Foundation
import MLX
import MLXLMCommon
import MLXLLM
import MLXNN
import MLXVLM
import Testing

@testable import NovaMLXEngine

/// Probe: the official FP8 checkpoint loaded the way the app loads it (VLM
/// factory, it has a `vision_config`). Opt-in, NOVA_Q4_MTP=1.
@Suite("Qwen4 MTP VLM-path probe")
struct Qwen4MtpVlmPathProbeTests {
    @Test("VLM load keeps the mtp head")
    func vlmLoadKeepsHead() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_MTP"] == "1",
              Self.dir != nil else { print("Q4-VLM-PROBE-SKIP"); return }
        let dir = Self.dir!
        MLXEngine.ensureChatTemplate(
            modelDir: MLXEngine.tokenizerDirectory(for: dir), modelId: dir.lastPathComponent,
            family: .qwen, architecture: "Qwen4MoeForConditionalGeneration")
        let container = try await VLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let box = try await container.perform { (model: any LanguageModel, _: any MLXLMCommon.Tokenizer) -> SendableBox<[String]> in
            var out: [String] = []
            let typeName: String = String(describing: type(of: model))
            out.append("Q4-VLM-PROBE type=\(typeName)")
            let isTarget: Bool = model is any MLXLMCommon.MtpTarget
            out.append("Q4-VLM-PROBE isMtpTarget=\(isTarget)")
            var block: Int = -1
            if let drafter = model as? any MLXLMCommon.MtpDrafter {
                block = drafter.mtpBlockSize
            }
            out.append("Q4-VLM-PROBE mtpBlockSize=\(block)")
            let qwen4: Bool = Qwen4MtpRouting.isQwen4(model)
            out.append("Q4-VLM-PROBE isQwen4=\(qwen4)")
            // Regression: an unqualified `as? any MtpDrafter` resolves to Nova's own
            // protocol here and reported the mlx-lm head as absent (block 0).
            let engineBlock: Int = MLXEngine.mtpHeadBlock(model)
            out.append("Q4-VLM-PROBE engine.mtpHeadBlock=\(engineBlock) isMtpTargetModel=\(MLXEngine.isMtpTargetModel(model))")
            #expect(engineBlock >= 2)
            #expect(MLXEngine.isMtpTargetModel(model))
            if let vlm = model as? Qwen4Exp {
                let named: [(String, Module)] = vlm.namedModules()
                out.append("Q4-VLM-PROBE vlm.named=\(named.map { $0.0 })")
                if let pair = named.first(where: { $0.1 is Qwen4ExpTextModel }),
                   let text = pair.1 as? Qwen4ExpTextModel
                {
                    let inner: [(String, Module)] = text.namedModules()
                    let hasMtp: Bool = inner.contains { $0.0 == "mtp" }
                    out.append("Q4-VLM-PROBE text.named=\(inner.map { $0.0 }) nativeMtpAvailable=\(text.nativeMtpAvailable) mtpNumHiddenLayers=\(text.configuration.mtpNumHiddenLayers) hasMtp=\(hasMtp)")
                }
            }
            return SendableBox(out)
        }
        let lines: [String] = box.value
        lines.forEach { print($0) }
    }

    static let dir: URL? = {
        for p in ["/Volumes/Samsung768/Models/Qwen/Qwen4-35B-A3B-FP8",
                  "/Volumes/WD/nova-models/Qwen4-35B-A3B-FP8"] where FileManager.default.fileExists(atPath: p) {
            return URL(fileURLWithPath: p)
        }
        return nil
    }()
}
