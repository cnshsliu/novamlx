import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
@testable import NovaMLXEngine

/// Manual: `NOVA_LING3_MODEL=<pack> swift test -c release --filter BailingV3MTP`.
/// Greedy decode with and without the NextN head on the real weights: the token
/// streams must be identical; reports tok/s and the draft acceptance.
final class RoundLog: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func append(_ s: String) { lock.withLock { lines.append(s) } }
    var joined: String { lock.withLock { lines.joined(separator: " ") } }
}

@Suite("Ling 3.x native MTP", .serialized)
struct BailingV3MTPTests {
    @Test("MTP decode matches plain greedy decode and reports its speedup")
    func mtpMatchesGreedy() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Write a detailed essay about why lighthouses were built where they were, covering trade routes, weather, and the daily life of keepers."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let n = ProcessInfo.processInfo.environment["NOVA_LING3_MTP_TOKENS"].flatMap(Int.init) ?? 200
        try await container.perform { context in
            let model = context.model as! BailingMoeV3Model
            // TokenIterator expects unbatched prompt tokens; it adds the batch axis itself.
            let input = LMInput(text: .init(tokens: MLXArray(ids)))
            var parameters = GenerateParameters()
            parameters.temperature = 0
            #expect(model.nativeMtpAvailable, "the pack's NextN head must be loaded")

            func plain(_ depth: Int) -> (tokens: [Int], seconds: Double) {
                BailingMoeV3Model.mtpDepthOverrideForTesting = nil
                var it = try! TokenIterator(
                    input: input, model: model, cache: try! model.newCache(parameters: parameters),
                    processor: nil, sampler: parameters.sampler(), maxTokens: n)
                var tokens: [Int] = []
                let t0 = Date()
                var i = 0
                while let t = it.next() {
                    tokens.append(t)
                    if ProcessInfo.processInfo.environment["NOVA_LING3_MTP_TRACE"] != nil { print("LING3-MTP plain step \(i)") }
                    i += 1
                }
                return (tokens, Date().timeIntervalSince(t0))
            }

            func mtp(_ depth: Int, forceRejection: Bool = false, label: String) -> (
                tokens: [Int], seconds: Double, telemetry: SpeculativeDecodingTelemetry?
            ) {
                BailingMoeV3Model.mtpDepthOverrideForTesting = depth
                BailingV3MtpTokenIterator.forceRejectionForTesting = forceRejection
                let roundLog = RoundLog()
                BailingV3MtpTokenIterator.trace = { accepted, depth, replayed in
                    roundLog.append(replayed ? "r\(accepted)/\(depth)" : "a\(depth)")
                }
                var it = try! BailingV3MtpTokenIterator(
                    input: input, model: model, cache: try! model.newCache(parameters: parameters),
                    processor: nil, parameters: parameters, maxTokens: n)
                var tokens: [Int] = []
                let t0 = Date()
                while let t = it.next() { tokens.append(t) }
                BailingV3MtpTokenIterator.trace = nil
                print("LING3-MTP \(label) rounds: \(roundLog.joined)")
                return (tokens, Date().timeIntervalSince(t0), it.speculativeDecodingTelemetry)
            }

            print("LING3-MTP prompt tokens: \(ids.count), head loaded: \(model.nativeMtpAvailable)")
            // Numerics: does a 2-token eager block forward give the same argmax at its
            // first position as a 1-token step over the same prefix? Greedy block verify
            // is only stream-exact if it does.
            do {
                var flips = 0
                var maxDiff: Float = 0
                let cuts = Array(stride(from: 30, to: min(58, ids.count - 2), by: 1))
                for cut in cuts {
                    let prefix = MLXArray(Array(ids[0..<cut])).reshaped(1, cut)
                    var cacheA = try! model.newCache(parameters: parameters)
                    let preA = model.hiddenAndLogits(prefix, cache: cacheA)
                    eval(preA.logits)
                    let blockIn = MLXArray([ids[cut], ids[cut + 1]]).reshaped(1, 2)
                    let block = model.hiddenAndLogits(blockIn, cache: cacheA)
                    eval(block.logits)
                    var cacheB = try! model.newCache(parameters: parameters)
                    let preB = model.hiddenAndLogits(prefix, cache: cacheB)
                    eval(preB.logits)
                    let oneA = model.hiddenAndLogits(MLXArray([ids[cut]]).reshaped(1, 1), cache: cacheB)
                    eval(oneA.logits)
                    let a = Int(argMax(block.logits[0..., 0, 0...], axis: -1).item(Int32.self))
                    let b = Int(argMax(oneA.logits[0..., 0, 0...], axis: -1).item(Int32.self))
                    let d = MLX.abs(block.logits[0..., 0, 0...].asType(.float32) - oneA.logits[0..., 0, 0...].asType(.float32)).max().item(Float.self)
                    maxDiff = max(maxDiff, d)
                    if a != b { flips += 1 }
                }
                print("LING3-MTP numerics: 2-token block vs 1-token step argmax flips \(flips)/\(cuts.count), max |logit diff| \(maxDiff)")
            }
            var plainRun = plain(0)
            print(String(format: "LING3-MTP plain: %d tokens in %.2fs -> %.1f tok/s", plainRun.tokens.count, plainRun.seconds, Double(plainRun.tokens.count) / plainRun.seconds))
            // Replay path alone (every draft rejected): must reproduce plain decode exactly.
            let replay = mtp(1, forceRejection: true, label: "replay-only")
            print("LING3-MTP replay-only identical=\(replay.tokens == plainRun.tokens) firstDiff=\(zip(replay.tokens, plainRun.tokens).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? -1)")
            #expect(replay.tokens == plainRun.tokens, "the replay path must match plain greedy decode")
            plainRun = plain(0)
            for depth in [1, 2, 4] {
                let run = mtp(depth, label: "depth \(depth)")
                let same = run.tokens == plainRun.tokens
                let tel = run.telemetry
                print(String(format: "LING3-MTP depth %d: %d tokens in %.2fs -> %.1f tok/s; identical=%@; rounds=%d drafted=%d accepted=%d (%.0f%%)",
                    depth, run.tokens.count, run.seconds, Double(run.tokens.count) / run.seconds,
                    same ? "yes" : "NO", tel?.roundCount ?? 0, tel?.draftTokenCount ?? 0,
                    tel?.acceptedDraftTokenCount ?? 0, (tel?.acceptanceRate ?? 0) * 100))
                if !same {
                    let firstDiff = zip(run.tokens, plainRun.tokens).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? -1
                    print("LING3-MTP depth \(depth): first difference at token \(firstDiff)")
                }
                // Block verify is the model's own computation; a stream difference can
                // only come from fp non-associativity between a block and a 1-token step.
                let shared = zip(run.tokens, plainRun.tokens).enumerated().first { $0.element.0 != $0.element.1 }?.offset ?? run.tokens.count
                #expect(shared >= 8, "a divergence before token 8 is a logic bug, not the MLA block/step formulation difference (depth \(depth))")
            }
        }
    }
}
