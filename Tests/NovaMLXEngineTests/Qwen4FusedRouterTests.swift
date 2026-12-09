import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import NovaMLXCore
import Testing
@testable import NovaMLXEngine

/// Fused MoE router (MoERouterFused, oMLX qwen35_moe_router) on the real
/// Qwen4-35B-A3B gate weights. Runs only with NOVA_Q4_FUSED_ROUTER_TEST=1.
@Suite(.serialized)
struct Qwen4FusedRouterTests {
    @Test("Fused router selects the composed expert set and keeps the block row-exact",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_FUSED_ROUTER_TEST"] == "1"))
    func matchesComposed() async throws {
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: MLXEngine.tokenizerLoader)
        let results = try await container.perform { context -> [(String, Bool)] in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return [("no text", false)] }
            var out: [(String, Bool)] = []
            for rows in [1, 2, 5, 8, 16] {
                for layer in [0, 9, 17, 25, 33, 39] {
                    for scale: Float in [0.3, 1.0] {
                        let r = Qwen4ExpProfiling.compareFusedRouter(text, layer: layer, rows: rows, scale: scale)
                        out.append((
                            "rows=\(rows) layer=\(layer) scale=\(scale) engaged=\(r.engaged) sets=\(r.setsEqual) "
                                + "maxScoreDiff=\(r.maxScoreDiff) logitsEqual=\(r.logitsEqual)",
                            r.engaged && r.setsEqual))
                    }
                    let exact = Qwen4ExpProfiling.fusedMoERowExact(text, layer: layer, rows: rows)
                    out.append(("rows=\(rows) layer=\(layer) blockRowExact=\(exact)", exact))
                }
            }
            return out
        }
        for (line, ok) in results {
            print("Q4-FUSED-ROUTER " + line)
            #expect(ok, "\(line)")
        }
    }
}
