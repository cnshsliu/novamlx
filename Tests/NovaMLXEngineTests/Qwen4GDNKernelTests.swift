import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import NovaMLXEngine

/// Fused GDN step vs composed path on the real checkpoint (NOVA_Q4_GDN_CMP=1).
@Suite(.serialized)
struct Qwen4GDNKernelCompareTests {
    @Test("prints Q4-GDN-CMP")
    func compare() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_GDN_CMP"] == "1" else { return }
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let report = try await container.perform { context -> String in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return "no text" }
            return [1, 2, 5, 8, 16].map { rows in
                let r = Qwen4ExpProfiling.compareFusedGDN(text, rows: rows)
                let per = r.perLayer.map { String(format: "%.4g", $0) }.joined(separator: ",")
                return "rows=\(rows) outMax=\(r.outMax) stateMax=\(r.stateMax) rowExact=\(r.rowExact) kernelRowExact=\(r.kernelRowExact) outAbsMax=\(r.outAbsMax) rollbackExact=\(r.rollbackExact) rollbackStateVsComposed=\(r.rollbackStateMaxVsComposed) prefixOn=\(r.prefixExactOn) prefixOff=\(r.prefixExactOff) perLayer=[\(per)]"
            }.joined(separator: "\n")
        }
        print("Q4-GDN-CMP\n" + report)
    }
}
