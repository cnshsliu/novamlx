import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Greedy speculative decoding for Ling 3.x with the pack's NextN (MTP) head.
///
/// One round drafts `depth` tokens from the head (depth 1 by default,
/// `NOVAMLX_BAILINGV3_MTP_DEPTH`), verifies them with one eager block forward of
/// the trunk, and emits the accepted drafts plus the bonus token the trunk
/// produced at the last accepted position (that bonus stays out of the cache,
/// exactly like DFlash). Output is identical to plain greedy decode.
///
/// The trunk is hybrid (35 KDA + 7 MLA layers): the MLA caches trim, but the
/// KDA recurrent state has no rewindable position, so a partial accept restores
/// a snapshot of every cache and replays the kept prefix through the trunk
/// (`KVCache.copy()` is cheap at decode lengths). The head is only ever fed the
/// pairs the trunk actually produced — (trunk hidden at t, token t+1) — so its
/// own KV stays contiguous and never needs a rollback; the drafted chain, if
/// depth > 1, runs on a copy that is discarded after the round.
///
/// Measured on Ling-3.2-air (release, M4 Max): the head accepts 78% of depth-1
/// drafts (53% at depth 2, 27% at depth 4), but a round costs ~2.2 decode steps
/// — the verify is an eager block forward, the compiled decode only covers one
/// token — so 200 tokens take 5.0 s against 4.1 s for plain decode at depth 1
/// (6.5 s / 9.5 s at depth 2 / 4). It pays off only with a compiled block
/// verify; hence opt-in (`NOVAMLX_BAILINGV3_MTP=1`).
///
/// The block forward is the model's prefill formulation (unabsorbed MLA), the
/// compiled decode its absorbed one; the two differ by up to ~3 in the logits
/// and flip ~14% of argmaxes, so the stream is a valid greedy decode but not
/// token-identical to plain decode (the replay path alone is exact).
public enum BailingV3MtpError: Error, Sendable, CustomStringConvertible {
    case headMissing
    case nonGreedy

    public var description: String {
        switch self {
        case .headMissing: "Ling has no NextN (MTP) head in this weight pack"
        case .nonGreedy: "Ling native MTP verifies greedily; sampling falls back to plain decode"
        }
    }
}

public struct BailingV3MtpTokenIterator: TokenIteratorProtocol {
    public let maxTokens: Int?
    public var tokenCount = 0
    public var promptPrefillTime: TimeInterval = 0.0
    public var state: LMOutput.State? { nil }

    private let model: BailingMoeV3Model
    private var mainCache: [KVCache]
    private var mtpCache: [KVCache]
    private var processor: LogitProcessor?
    private let depth: Int
    private let head: BailingV3MTPHead

    private var pending: [Int] = []
    private var pendingIndex = 0
    /// Trunk's final-normed hidden at the last confirmed position `[1, 1, D]`.
    private var lastHidden: MLXArray
    /// Last emitted token (not yet in the cache).
    private var lastToken: Int
    /// Processed logits row at the last confirmed position.
    private var lastLogits: MLXArray
    /// Head output for the last confirmed pair `[1, 1, D]`; its lm_head argmax is the next draft.
    private var headOut: MLXArray

    /// Tests: called after every round with (accepted, depth, replayed).
    nonisolated(unsafe) public static var trace: (@Sendable (Int, Int, Bool) -> Void)?
    /// Tests: when set, every round is treated as a rejection (replay path only).
    nonisolated(unsafe) public static var forceRejectionForTesting = false

    private var rounds = 0
    private var drafted = 0
    private var accepted = 0
    private var targetCalls = 0
    private var draftCalls = 0

    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        guard rounds > 0 else { return nil }
        return SpeculativeDecodingTelemetry(
            roundCount: rounds, draftTokenCount: drafted, acceptedDraftTokenCount: accepted,
            targetModelCallCount: targetCalls, draftModelCallCount: draftCalls,
            targetVerifiedTokenCount: drafted + rounds, emittedTokenCount: tokenCount)
    }

    public init(
        input: LMInput, model: BailingMoeV3Model, cache: [KVCache]?, processor: LogitProcessor?,
        parameters: GenerateParameters, maxTokens: Int?
    ) throws {
        guard let head = model.mtp else { throw BailingV3MtpError.headMissing }
        guard parameters.temperature == 0 else { throw BailingV3MtpError.nonGreedy }
        self.model = model
        self.head = head
        self.mainCache = try cache ?? model.newCache(parameters: parameters)
        self.mtpCache = head.newCache(parameters: parameters)
        self.processor = processor
        self.depth = Swift.max(1, model.mtpBlockSize - 1)
        self.maxTokens = maxTokens

        let t0 = Date()
        var prompt = input.text.tokens
        if prompt.ndim == 1 { prompt = prompt.reshaped(1, -1) }
        let length = prompt.dim(1)
        guard length > 1 else { throw BailingV3MtpError.headMissing }

        // Trunk prefill: hidden states and the first token's logits.
        let step = model.hiddenAndLogits(prompt, cache: mainCache)
        // Head prefill over the prompt pairs (h_t, x_{t+1}) for t < length - 1.
        let headInputs = model.mtpEmbed(prompt[0..., 1..<length])
        let headAll = head(hidden: step.hidden[0..., ..<(length - 1)], tokenEmbed: headInputs, cache: mtpCache[0])
        eval([step.logits, headAll])
        let row = step.logits[0..., -1, 0...]
        lastHidden = step.hidden[0..., -1, 0...].expandedDimensions(axis: 1)
        lastLogits = row
        headOut = headAll[0..., -1, 0...].expandedDimensions(axis: 1)
        let first = Int(argMax(row, axis: -1).item(Int32.self))
        lastToken = first
        pending = [first]
        promptPrefillTime = Date().timeIntervalSince(t0)
        // The processor's prompt pass comes after the prefill so its state is in
        // step with the tokens the iterator has emitted.
        self.processor?.prompt(input.text.tokens)
        lastLogits = processed(step.logits[0..., -1, 0...])
        pending[0] = Self.argmax(lastLogits)
    }

    private mutating func processed(_ logits: MLXArray) -> MLXArray {
        var row = logits
        if let processor { row = processor.process(logits: row) }
        return row
    }

    private static func argmax(_ row: MLXArray) -> Int {
        Int(argMax(row, axis: -1).item(Int32.self))
    }

    public mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if pendingIndex >= pending.count {
            pending.removeAll(keepingCapacity: true)
            pendingIndex = 0
            speculateRound()
            if pending.isEmpty { return nil }
        }
        let token = pending[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        return token
    }

    /// The processor sees the sequence in order, like DFlash's argmaxRows.
    private mutating func rowArgmax(_ logits: MLXArray) -> Int {
        Self.argmax(processed(logits))
    }

    private mutating func speculateRound() {
        if let maxTokens, tokenCount >= maxTokens { return }
        rounds += 1

        // 1. Draft `depth` tokens: the first from the pending head output, the rest
        //    chained on the head's own output over a throwaway copy of its cache.
        var drafts: [Int] = []
        var h = headOut
        var chainCache = mtpCache.map { $0.copy() }
        var chainOuts: [MLXArray] = []
        var draftLogits = model.mtpLmHead(h)
        draftCalls += 1
        for _ in 0..<depth {
            eval(draftLogits)
            let d = rowArgmax(draftLogits[0..., -1, 0...])
            drafts.append(d)
            chainOuts.append(h)
            if drafts.count < depth {
                h = model.mtpForward(
                    tokenEmbed: model.mtpEmbed(MLXArray([Int32(d)]).reshaped(1, 1)), hidden: h,
                    cache: chainCache)
                draftLogits = model.mtpLmHead(h)
                draftCalls += 1
            }
        }
        drafted += drafts.count
        _ = chainOuts

        // 2. Verify: one eager block forward over the emitted token plus the drafts.
        let backup = mainCache.map { $0.copy() }
        let verifyIds = MLXArray([lastToken] + drafts).reshaped(1, depth + 1)
        var step = model.hiddenAndLogits(verifyIds, cache: mainCache)
        eval(step.logits)
        targetCalls += 1

        var acceptedCount = 0
        for i in 0..<depth {
            if rowArgmax(step.logits[0..., i, 0...]) == drafts[i] {
                acceptedCount += 1
            } else {
                break
            }
        }
        accepted += acceptedCount
        if Self.forceRejectionForTesting { acceptedCount = 0 }
        let replayed = acceptedCount < depth

        // 3. Partial accept: restore the snapshot and replay the kept prefix.
        if replayed {
            restoreMainCache(from: backup)
            let kept = [lastToken] + Array(drafts.prefix(acceptedCount))
            step = model.hiddenAndLogits(MLXArray(kept).reshaped(1, kept.count), cache: mainCache)
            eval(step.logits, step.hidden)
            targetCalls += 1
        }

        let bonus = rowArgmax(step.logits[0..., -1, 0...])
        lastLogits = processed(step.logits[0..., -1, 0...])
        pending = Array(drafts.prefix(acceptedCount)) + [bonus]

        // 4. Feed the head the pairs the trunk actually produced:
        //    (h_t, x_{t+1}) for t = last confirmed position .. last replayed position,
        //    where x is the emitted token following each trunk hidden.
        let pairs = acceptedCount + 2
        var hiddenRows = [lastHidden]
        var tokenRows = [lastToken]
        for i in 0..<acceptedCount {
            hiddenRows.append(step.hidden[0..., i, 0...].reshaped(1, 1, -1))
            tokenRows.append(drafts[i])
        }
        // The pair at the last replayed position takes the bonus as its token.
        hiddenRows.append(step.hidden[0..., -1, 0...].expandedDimensions(axis: 1))
        tokenRows.append(bonus)
        let hiddenBlock = concatenated(hiddenRows, axis: 1)
        let tokenBlock = MLXArray(tokenRows).reshaped(1, pairs)
        let out = head(hidden: hiddenBlock, tokenEmbed: model.mtpEmbed(tokenBlock), cache: mtpCache[0])
        eval(out)
        headOut = out[0..., -1, 0...].expandedDimensions(axis: 1)
        lastHidden = step.hidden[0..., -1, 0...].expandedDimensions(axis: 1)
        lastToken = bonus
        Self.trace?(acceptedCount, depth, replayed)
    }

    private mutating func restoreMainCache(from backup: [KVCache]) {
        guard backup.count == mainCache.count else { return }
        for index in mainCache.indices {
            var live = mainCache[index]
            let saved = backup[index]
            if let liveBase = live as? BaseKVCache, let savedBase = saved as? BaseKVCache {
                live.state = saved.state
                liveBase.offset = savedBase.offset
            } else {
                live.metaState = saved.metaState
                live.state = saved.state
            }
            mainCache[index] = live
        }
    }
}
