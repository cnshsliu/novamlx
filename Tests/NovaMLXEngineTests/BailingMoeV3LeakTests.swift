import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import NovaMLXEngine

/// Manual: does a compiled-decode model release its weights when it is dropped?
/// `NOVA_LING3_MODEL=<pack> swift test -c release --filter leakProbe`
@Suite("Ling 3.x weight release", .serialized)
struct BailingMoeV3LeakTests {
    private static func gb(_ bytes: Int) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }

    @Test("weights are freed after the model is dropped: eager vs compiled")
    func leakProbe() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        /// `release` mirrors what ModelContainer.unload() does on the MLX thread.
        func run(compiled: Bool, release: Bool) async throws -> (String, Int) {
            let afterDecode: String = try await {
                let container = try await LLMModelFactory.shared.loadContainer(
                    from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
                return try await container.perform { context -> String in
                    let model = context.model as! BailingMoeV3Model
                    let cache = try model.newCache(parameters: nil)
                    // Mirror the server: traces and release both on the MLX executor thread.
                    MLXGPUExecutor.shared.sync {
                        var out = model(MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)]).reshaped(1, 4), cache: cache)
                        eval(out)
                        for _ in 0..<3 {
                            out = model.model.forward(MLXArray(Int32(5)).reshaped(1, 1), cache: cache, useCompiledDecode: compiled)
                            eval(out)
                        }
                        if release { (model as any CompiledDecodeReporting).releaseCompiledDecode() }
                    }
                    return "after decode active \(Self.gb(Memory.activeMemory))"
                }
            }()
            // Scope ended: the container (and with it the model) should be released like an unload.
            Memory.clearCache()
            try? await Task.sleep(nanoseconds: 5_000_000_000)
            let active = Memory.activeMemory
            return (afterDecode + " → after drop + clearCache +5s active \(Self.gb(active))", active)
        }
        let (eager, eagerGB) = try await run(compiled: false, release: false)
        print("LING3-LEAK eager: \(eager)")
        #expect(eagerGB < 1_000_000_000, "eager weights must be freed")
        // Dropped from another thread without an explicit release: this used to keep
        // the whole model alive because MLX's compile cache was thread-local and the
        // erase in CompiledFunction.deinit missed (Scripts/patch-mlx-compile-cache.swift
        // makes the cache process-global). The unload path still releases explicitly.
        let (compiledNoRelease, leakedGB) = try await run(compiled: true, release: false)
        print("LING3-LEAK compiled, dropped without release: \(compiledNoRelease)")
        // Known gap: a few segments' worth of arrays (5-26 GB of 71) still outlive the
        // drop even with the global cache; before the patch this was the whole model.
        #expect(leakedGB < 40_000_000_000, "the compile cache must erase traces from any thread")
        // With the release on the tracing thread nothing further is retained.
        let (compiled, compiledGB) = try await run(compiled: true, release: true)
        print("LING3-LEAK compiled, released on the tracing thread: \(compiled)")
        #expect(compiledGB <= leakedGB + 1_000_000_000,
            "the explicit release must not retain more than dropping without it")
    }
}
