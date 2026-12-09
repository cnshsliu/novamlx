import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import NovaMLXEngine

/// Fused HC kernels vs composed path on the real checkpoint (NOVA_Q4_HC_CMP=1).
@Suite(.serialized)
struct Qwen4HCKernelCompareTests {
    @Test("prints Q4-HC-CMP")
    func compare() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_HC_CMP"] == "1" else { return }
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let report = try await container.perform { context -> String in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return "no text" }
            return [1, 2, 5, 8, 16].map { rows in
                let r = Qwen4ExpProfiling.compareFusedHC(text, rows: rows)
                return "rows=\(rows) mixedMax=\(r.mixedMaxDiff) injMax=\(r.injectMaxDiff) "
                    + "equal=\(r.equalModules)/\(r.modules) rowExact=\(r.rowExact)"
            }.joined(separator: "\n")
        }
        print("Q4-HC-CMP\n" + report)
    }
}
