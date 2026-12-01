import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest
@testable import NovaMLXEngine

/// Manual: `NOVA_LING3_TIE_DIR=<tiered> NOVA_LING3_EAGER_DIR=<plain pack>
/// swift test -c release --filter TierLingParity`. Same prompt through the eager
/// pack and the TIE layout: the logits must agree.
final class TierLingParityTests: XCTestCase {
    func testTieMatchesEagerLogits() async throws {
        guard let tieDir = ProcessInfo.processInfo.environment["NOVA_LING3_TIE_DIR"],
              let eagerDir = ProcessInfo.processInfo.environment["NOVA_LING3_EAGER_DIR"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let ids: [Int] = [151337, 8991, 315, 279, 304]  // some real ids

        // Eager reference.
        let eagerContainer = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: eagerDir), using: MLXEngine.tokenizerLoader)
        let reference = await eagerContainer.perform { context -> SendableBox<[Float]> in
            let model = context.model as! BailingMoeV3Model
            let cache = try! model.newCache(parameters: nil)
            let logits = model(MLXArray(ids).reshaped(1, -1), cache: cache)
            eval(logits)
            return SendableBox(logits[0..., -1, 0...].asArray(Float.self))
        }
        // Drop the eager model before loading the tiered one.
        var eagerVar: MLXLMCommon.ModelContainer? = eagerContainer
        eagerVar = nil
        MLX.Memory.clearCache()
        try await Task.sleep(nanoseconds: 2_000_000_000)

        // TIE.
        let url = URL(fileURLWithPath: tieDir)
        let manifest = try XCTUnwrap(TierManifestLoader.loadIfPresent(modelDir: url))
        let policy = TieredOffloadPolicy(manifest: manifest, modelDir: url, metrics: nil)
        try await policy.weightManager.bind(modelDir: url, manifest: manifest)
        TierHookInstallator.installIfNeeded()
        let tieContainer = try await LLMModelFactory.shared.loadContainer(
            from: url, using: MLXEngine.tokenizerLoader)
        let modelBox = await tieContainer.perform { context in SendableBox(context.model) }
        _ = await TierHookCoordinator.shared.register(model: modelBox.value, policy: policy, strategy: manifest.strategy)
        let got = await tieContainer.perform { context -> SendableBox<[Float]> in
            let model = context.model as! BailingMoeV3Model
            // Non-Linear shard tensors, as MLXEngine.loadTierShardParameters does.
            var hooked: Set<String> = []
            for (path, module) in model.leafModules().flattened() where module is Linear || module is SwitchLinear {
                hooked.insert(path)
            }
            var parameters: [String: MLXArray] = [:]
            for entry in manifest.layers ?? [] {
                guard let tensors = try? policy.weightManager.readLayer(layer: entry.layer) else { continue }
                for (name, tensor) in tensors {
                    let path: String
                    if let dot = name.lastIndex(of: "."),
                       [".weight", ".bias", ".scales", ".biases"].contains(String(name[dot...])) {
                        path = String(name[..<dot])
                    } else {
                        path = name
                    }
                    if !hooked.contains(path) { parameters[name] = tensor }
                }
            }
            model.update(parameters: ModuleParameters.unflattened(parameters))
            let cache = try! model.newCache(parameters: nil)
            let logits = model(MLXArray(ids).reshaped(1, -1), cache: cache)
            eval(logits)
            return SendableBox(logits[0..., -1, 0...].asArray(Float.self))
        }
        let a = reference.value, b = got.value
        let maxDiff = zip(a, b).map { abs($0 - $1) }.max() ?? 0
        let scale = a.map { abs($0) }.max() ?? 0
        let topA = a.enumerated().max { $0.element < $1.element }!.offset
        let topB = b.enumerated().max { $0.element < $1.element }!.offset
        print(String(format: "TIE-PARITY logits max |diff| %.4f (scale %.1f); argmax eager=%d tie=%d same=%@", maxDiff, scale, topA, topB, topA == topB ? "yes" : "NO"))
        XCTAssertLessThan(maxDiff, 0.05 * max(1, scale), "TIE logits must match the eager pack")
    }
}
