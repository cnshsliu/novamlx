import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import NovaMLXEngine

/// Manual diagnostic: what does a compiled-decode cycle of Ling 3.x leave behind?
///
/// Findings (2026-11-29, see `[ReleaseTrace]` in MLXEngine.unloadModel):
/// - Eager decode never leaves anything behind.
/// - A bare `compile` closure that captures a weight — single, chained, called
///   repeatedly — never leaves anything behind either.
/// - The full `decodeStep` does, intermittently: 0–5 units of ~0.8 MB per cycle
///   with this fixture (on the real model ~10 GB per load/unload cycle from the
///   second load on). The units are not any one compiled segment: every
///   `CompiledDecodeSegmentCache` segment is erased (registry empty), clearing
///   MLX's whole compile cache frees nothing, no model object survives (`heap`),
///   and a dummy eval on the MLX thread frees nothing.
///
/// `BAILING_V3_FIXTURE=/tmp/ling32/fixture swift test --filter leakCycles`
@Suite("Ling 3.x fixture leak cycles", .serialized)
struct BailingMoeV3LeakFixtureTests {
    private static func mb(_ bytes: Int) -> String { String(format: "%.1f MB", Double(bytes) / 1e6) }

    private static func loadFixture() throws -> BailingMoeV3Model {
        let dir = ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"]!
        let url = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data)
        let model = BailingMoeV3Model(config)
        let raw = try MLX.loadArrays(url: url.appendingPathComponent("model.safetensors"))
        let predicate = model.castPredicate ?? { _ in true }
        var halfWeights = [String: MLXArray]()
        for (key, value) in raw {
            halfWeights[key] = predicate(key) ? value.asType(.bfloat16) : value
        }
        try model.update(
            parameters: ModuleParameters.unflattened(model.sanitize(weights: halfWeights)), verify: [.all])
        return model
    }

    @Test("compiled decode cycles leave arrays behind, eager and bare compile do not")
    func leakCycles() async throws {
        guard ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] != nil else { return }
        await CustomModelRegistration.ensureRegistered()

        /// One load / decode / drop cycle; `afterDrop` is measured with the model gone,
        /// the cache cleared and a probe eval run on the MLX thread.
        func cycle(compiled: Bool, release: Bool, steps: Int = 3) async throws -> Int {
            var model: BailingMoeV3Model? = try Self.loadFixture()
            let tokens = try MLX.loadArrays(
                url: URL(fileURLWithPath: ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"]!)
                    .appendingPathComponent("ref.safetensors"))["tokens"]!
            MLXGPUExecutor.shared.sync {
                // The MLX pthread has no autorelease pool of its own.
                autoreleasepool {
                    let cache = try! model!.newCache(parameters: nil)
                    var out = model!(tokens[0..<7].reshaped(1, 7), cache: cache)
                    eval(out)
                    for _ in 0..<steps {
                        out = model!.model.forward(
                            MLXArray(Int32(5)).reshaped(1, 1), cache: cache, useCompiledDecode: compiled)
                        eval(out)
                    }
                    if release { (model! as any CompiledDecodeReporting).releaseCompiledDecode() }
                }
            }
            model = nil
            Memory.clearCache()
            try? await Task.sleep(nanoseconds: 200_000_000)
            let afterDrop = Memory.activeMemory
            MLXGPUExecutor.shared.sync { eval(MLXArray.zeros([1])) }
            let afterProbe = Memory.activeMemory
            print(
                "FIXTURE-LEAK   drop → \(Self.mb(afterDrop)), probe eval → \(Self.mb(afterProbe)), live segments: \(CompiledDecodeSegmentCache.liveSegmentDescription())"
            )
            return afterDrop
        }

        func run(_ label: String, cycles: Int, compiled: Bool, release: Bool) async throws {
            var previous = Memory.activeMemory
            var deltas: [Int] = []
            for _ in 1...cycles {
                let after = try await cycle(compiled: compiled, release: release)
                deltas.append(after - previous)
                previous = after
            }
            print("FIXTURE-LEAK \(label): growth per cycle \(deltas.map { Self.mb($0) }), total \(Self.mb(deltas.reduce(0, +)))")
        }

        // Control: bare compiled closures capturing weights, chained and re-called.
        var previous = Memory.activeMemory
        var deltas: [Int] = []
        for _ in 1...8 {
            MLXGPUExecutor.shared.sync {
                func once() {
                    let w1 = MLXArray.zeros([2048, 2048], dtype: .float32)
                    let w2 = MLXArray.zeros([2048, 2048], dtype: .float32)
                    let f1: ([MLXArray]) -> [MLXArray] = compile { a in [matmul(a[0], w1)] }
                    let f2: ([MLXArray]) -> [MLXArray] = compile { a in [matmul(a[0], w2) + a[0]] }
                    let x = MLXArray.zeros([8, 2048], dtype: .float32)
                    for _ in 0..<3 { eval(f2(f1([x]))) }
                }
                once()
            }
            Memory.clearCache()
            try? await Task.sleep(nanoseconds: 100_000_000)
            deltas.append(Memory.activeMemory - previous)
            previous = Memory.activeMemory
        }
        print("FIXTURE-LEAK bare chained compile: growth per cycle \(deltas.map { Self.mb($0) })")

        _ = try await cycle(compiled: true, release: true)  // warms kernels and libraries
        try await run("compiled + release", cycles: 10, compiled: true, release: true)
        try await run("compiled, dropped without release", cycles: 10, compiled: true, release: false)
        try await run("eager", cycles: 6, compiled: false, release: false)
    }
}
