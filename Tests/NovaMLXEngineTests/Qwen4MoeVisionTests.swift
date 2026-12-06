import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing

@testable import NovaMLXEngine

/// Qwen4-35B-A3B with vision (qwen4_moe on the Qwen4Exp VLM port) against the
/// mlx-lm PR #2141 reference. Opt-in (NOVA_Q4V=1, loads ~20 GB); `/tmp/q4v_ref.py`
/// writes `/tmp/q4v_ref.safetensors` (prompt ids, pixel values (3, H, W), first-step
/// logits, greedy ids). Feeds the reference pixels, so preprocessing is not tested.
@Suite("Qwen4-35B-A3B vision")
struct Qwen4MoeVisionTests {
    static let modelPath = "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit"
    static let refPath = "/tmp/q4v_ref.safetensors"

    static var enabled: Bool {
        ProcessInfo.processInfo.environment["NOVA_Q4V"] == "1"
            && FileManager.default.fileExists(atPath: modelPath + "/config.json")
            && FileManager.default.fileExists(atPath: refPath)
    }

    /// (3, H, W) pixels as `QwenVL.patchify` rows: one frame repeated over T = 2.
    static func patchify(_ px: MLXArray, patch: Int = 16, merge: Int = 2) -> (MLXArray, THW) {
        let (c, h, w) = (px.dim(0), px.dim(1), px.dim(2))
        let (gh, gw) = (h / patch, w / patch)
        var x = tiled(px.expandedDimensions(axis: 0), repetitions: [2, 1, 1, 1])
        x = x.reshaped(1, 2, c, gh / merge, merge, patch, gw / merge, merge, patch)
        x = x.transposed(0, 3, 6, 4, 7, 2, 1, 5, 8).reshaped(gh * gw, c * 2 * patch * patch)
        return (x, THW(1, gh, gw))
    }

    @Test("prefill top-5 and greedy ids match mlx-lm")
    func matchesReference() async throws {
        guard Self.enabled else { print("Q4V-SKIP"); return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await VLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: Self.modelPath), using: MLXEngine.tokenizerLoader)
        let ref = try loadArrays(url: URL(fileURLWithPath: Self.refPath))
        let refTop5 = argSort(-ref["logits"]![0], axis: -1)[0 ..< 5].asArray(Int32.self)
        let refGreedy = ref["greedy"]!.asArray(Int32.self)

        let (top5, greedy) = try await container.perform { context -> ([Int32], [Int32]) in
            let ref = try loadArrays(url: URL(fileURLWithPath: Self.refPath))
            let ids = ref["ids"]!
            let (pixels, grid) = Self.patchify(ref["pixels"]!)
            let model = context.model
            let cache = try model.newCache(parameters: nil)
            let input = LMInput(
                text: .init(tokens: ids), image: .init(pixels: pixels, frames: [grid]))
            guard case .logits(let out) = try model.prepare(
                input, cache: cache, state: nil, prefill: PrefillParameters())
            else { throw CancellationError() }
            var logits = out.logits[0..., -1, 0...].asType(.float32)
            let top5 = argSort(-logits[0], axis: -1)[0 ..< 5].asArray(Int32.self)
            var y = argMax(logits, axis: -1)
            var greedy: [Int32] = []
            for _ in 0 ..< refGreedy.count {
                greedy.append(y.item(Int32.self))
                logits = model(y.reshaped(1, 1), cache: cache)[0..., -1, 0...]
                y = argMax(logits, axis: -1)
            }
            return (top5, greedy)
        }
        print("Q4V top5 swift=\(top5) ref=\(refTop5)")
        print("Q4V greedy swift=\(greedy)")
        print("Q4V greedy ref  =\(refGreedy)")
        #expect(top5.first == refTop5.first)
        let agree = zip(greedy, refGreedy).prefix { $0 == $1 }.count
        print("Q4V greedy agree \(agree)/\(refGreedy.count)")
        #expect(agree >= 20)
    }
}

@Suite("Qwen4 image positions")
struct Qwen4ImagePositionTests {
    /// mlx-lm `_image_deltas` for text, a 2×3 image run, text: the image's t is its
    /// start, h/w add the row/col, and the text after continues one past max(h, w).
    @Test func matchesMlxLm() throws {
        let ids = [1, 2, 9, 9, 9, 9, 9, 9, 3, 4]
        let (pos, delta) = try Qwen4Exp.imagePositions(
            ids: ids, grids: [(2, 3)], imageTokenId: 9, videoTokenId: 8, offset: 0)
        let p = pos.reshaped(3, -1).asArray(Int32.self)
        #expect(Array(p[0 ..< 10]) == [0, 1, 2, 2, 2, 2, 2, 2, 5, 6])
        #expect(Array(p[10 ..< 20]) == [0, 1, 2, 2, 2, 3, 3, 3, 5, 6])
        #expect(Array(p[20 ..< 30]) == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6])
        #expect(delta == 6 - 9)
    }

    @Test func interleavedAxes() {
        // sections [11, 11, 10] over 32 pairs: h on 1, 4, …, 31; w on 2, 5, …, 29.
        let axes = qwen4MRoPEAxes(sections: [11, 11, 10], half: 32)
        #expect(axes[0] == 0 && axes[1] == 1 && axes[2] == 2 && axes[3] == 0)
        #expect(axes[31] == 1 && axes[29] == 2 && axes[30] == 0)
    }
}
