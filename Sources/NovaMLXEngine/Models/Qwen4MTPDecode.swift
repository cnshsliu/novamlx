import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

/// Greedy speculative decoding for Qwen4-35B-A3B with its native MTP head
/// (`mtp.*`, one hyper-connection decoder layer). Follows mlx-vlm
/// `qwen4_exp_mtp` + `AutoregressiveMTPDraftModel`:
///
/// - The head takes pairs (target pre-mixer hidden at t, token t+1) and returns
///   its own pre-mixer hidden; `mtpLmHead` mixes it with the head's mixer and
///   projects with the target lm_head. Its argmax drafts token t+2.
/// - Drafts chain on the head's own hidden (`depth` drafts per round). Chained
///   pairs stay in the head cache when accepted and are trimmed when rejected;
///   accepted pairs not yet in the cache and the bonus pair are then fed with
///   the target's verify hidden.
/// - The trunk verifies `[last, drafts...]` in one block forward. Its linear
///   (GatedDeltaNet / PLE) layers keep recurrent state that cannot be trimmed,
///   so a partial accept restores the pre-verify state of those slots, trims
///   the attention caches, and replays the kept prefix.
public enum Qwen4MtpError: Error, Sendable, CustomStringConvertible {
    case headMissing
    case nonGreedy
    case promptTooShort

    public var description: String {
        switch self {
        case .headMissing: "Qwen4 checkpoint has no native MTP head (mtp.*)"
        case .nonGreedy: "Qwen4 native MTP verifies greedily; sampling uses plain decode"
        case .promptTooShort: "Qwen4 native MTP needs a prompt of at least 2 tokens"
        }
    }
}

/// Which requests use ``Qwen4MtpTokenIterator`` in the app. Pure decision so the
/// route is unit-tested without a 45 GB checkpoint.
///
/// Opt-in: the block verify is ~2 decode steps per round, so prose prompts (low
/// accept rate) get slower than plain decode while code prompts gain ~1.6x. A
/// request runs MTP only when it asks for it (`use_mtp: true`, or the model's
/// `native_mtp` switch set explicitly on) and nothing else forces serial decode.
public enum Qwen4MtpRouting: Sendable {
    public struct Decision: Sendable, Equatable {
        public let enabled: Bool
        /// Why the request stays on plain decode; nil when enabled.
        public let reason: String?
    }

    /// `optIn`: the request asked for native MTP (`useNativeMtp == true`).
    /// `switchOff`: the request or model switch turned native MTP off.
    public static func decide(
        headPresent: Bool,
        cacheRollbackSafe: Bool,
        temperature: Float,
        hasGrammar: Bool,
        optIn: Bool,
        switchOff: Bool
    ) -> Decision {
        if !optIn { return Decision(enabled: false, reason: "not requested (opt-in: use_mtp / native_mtp)") }
        if switchOff { return Decision(enabled: false, reason: "native MTP off by setting/request") }
        if !headPresent { return Decision(enabled: false, reason: "checkpoint has no MTP head") }
        if hasGrammar { return Decision(enabled: false, reason: "grammar request") }
        if temperature != 0 { return Decision(enabled: false, reason: "sampling") }
        if !cacheRollbackSafe {
            return Decision(enabled: false, reason: "prefix cache hit or cache cannot roll back")
        }
        return Decision(enabled: true, reason: nil)
    }

    /// The Qwen4-35B-A3B module types that carry the `mtp.*` head.
    public static func isQwen4(_ model: any LanguageModel) -> Bool {
        model is Qwen4Exp || model is Qwen4ExpModel || model is Qwen4ExpTextModel
    }
}

public struct Qwen4MtpTokenIterator: TokenIteratorProtocol {
    public typealias Model = any MLXLMCommon.MtpTarget & MLXLMCommon.MtpDrafter

    public let maxTokens: Int?
    public var tokenCount = 0
    public var promptPrefillTime: TimeInterval = 0.0
    public var state: LMOutput.State? { nil }

    private let model: Model
    private var mainCache: [KVCache]
    private var headCache: [KVCache]
    private var processor: LogitProcessor?
    private let depth: Int
    /// oMLX's adaptive depth controller (`MTPDepthController`), or nil when
    /// `NOVAMLX_QWEN4_MTP_ADAPTIVE=0` keeps the fixed `depth`.
    private var depthController: MTPDepthController?

    private var pending: [Int] = []
    private var pendingIndex = 0
    /// Last emitted token; not yet in the trunk cache.
    private var lastToken: Int
    /// Head draft for the token after `lastToken`, and the head hidden it came from.
    private var seedToken: Int
    private var seedHidden: MLXArray

    private var rounds = 0
    private var drafted = 0
    private var accepted = 0
    private var targetCalls = 0
    private var draftCalls = 0

    /// Tests: called after every round with (accepted, depth, replayed).
    nonisolated(unsafe) public static var trace: (@Sendable (Int, Int, Bool) -> Void)?

    public var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? {
        guard rounds > 0 else { return nil }
        return SpeculativeDecodingTelemetry(
            roundCount: rounds, draftTokenCount: drafted, acceptedDraftTokenCount: accepted,
            targetModelCallCount: targetCalls, draftModelCallCount: draftCalls,
            targetVerifiedTokenCount: drafted + rounds, emittedTokenCount: tokenCount)
    }

    /// `NOVAMLX_QWEN4_MTP_ADAPTIVE=1` lets the oMLX depth controller choose the
    /// drafts per round instead of the fixed `NOVAMLX_QWEN4_MTP_DEPTH`. Default
    /// off until measured end to end on this model (`Qwen4MtpDecodeTests`).
    public static var adaptiveDepth: Bool {
        ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_MTP_ADAPTIVE"] == "1"
    }

    /// Ceiling for the controller; oMLX's `mtp_adaptive_max_depth`.
    public static var adaptiveMaxDepth: Int {
        let env = ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_MTP_ADAPTIVE_MAX"]
        return Swift.min(Swift.max(Int(env ?? "") ?? 3, 1), 7)
    }

    /// Drafts per round (`NOVAMLX_QWEN4_MTP_DEPTH`, default 2). mlx-vlm chains the
    /// single released head up to 3 times. Measured in `Qwen4MtpDecodeTests`:
    /// depth 2 is the best of 1...3 on code prompts (~1.6x plain greedy).
    public static var defaultDepth: Int {
        let env = ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_MTP_DEPTH"]
        return Swift.min(Swift.max(Int(env ?? "") ?? 2, 1), 7)
    }

    /// Caches this iterator can roll back: recurrent `ArraysCache` slots are
    /// snapshotted, attention `KVCacheSimple` (QSAKVCache) is trimmed.
    public static func supportsRollback(_ cache: [KVCache]) -> Bool {
        cache.allSatisfy { ($0 is ArraysCache) || type(of: $0) == QSAKVCache.self }
    }

    public init(
        input: LMInput, model: Model, cache: [KVCache]?, processor: LogitProcessor?,
        parameters: GenerateParameters, maxTokens: Int?, depth: Int = Self.defaultDepth
    ) throws {
        guard model.mtpBlockSize >= 2 else { throw Qwen4MtpError.headMissing }
        guard parameters.temperature == 0 else { throw Qwen4MtpError.nonGreedy }
        self.model = model
        self.mainCache = try cache ?? model.newCache(parameters: parameters)
        self.headCache = model.mtpNewCache(parameters: parameters)
        self.processor = processor
        self.depth = depth
        self.depthController = Self.adaptiveDepth
            ? MTPDepthController(maxDepth: Swift.max(depth, Self.adaptiveMaxDepth)) : nil
        self.maxTokens = maxTokens

        let t0 = Date()
        var prompt = input.text.tokens
        if prompt.ndim == 1 { prompt = prompt.reshaped(1, -1) }
        let length = prompt.dim(1)
        guard length > 1 else { throw Qwen4MtpError.promptTooShort }

        // Trunk prefill in chunks (the prefill step size bounds activation memory).
        let chunk = Swift.max(parameters.prefill.stepSize ?? 2048, 512)
        var start = 0
        var step: (hidden: MLXArray, logits: MLXArray)! = nil
        var hiddenParts: [MLXArray] = []
        while start < length {
            let end = Swift.min(start + chunk, length)
            step = model.mtpHiddenAndLogits(prompt[0..., start ..< end], cache: mainCache)
            hiddenParts.append(step.hidden)
            eval(step.hidden, mainCache.flatMap { $0.innerState() })
            start = end
        }
        self.processor?.prompt(input.text.tokens)
        var row = step.logits[0..., -1, 0...]
        if let p = self.processor { row = p.process(logits: row) }
        let first = Int(argMax(row, axis: -1).item(Int32.self))
        self.processor?.didSample(token: MLXArray(Int32(first)))

        // Head prefill over (h_t, x_{t+1}) for every prompt position, the last
        // pair taking the first generated token (mlx-vlm prefill_from_target_hidden).
        let hidden = concatenated(hiddenParts, axis: 1)
        let shifted = concatenated(
            [prompt[0..., 1...].asType(.int32), MLXArray([Int32(first)]).reshaped(1, 1)], axis: 1)
        let headOut = model.mtpForward(
            tokenEmbed: model.mtpEmbed(shifted), hidden: hidden, cache: headCache)
        let seedRow = headOut[0..., (-1)..., 0...]
        let seed = argMax(model.mtpLmHead(seedRow)[0..., -1, 0...], axis: -1)
        eval(seed, seedRow)
        self.lastToken = first
        self.seedToken = Int(seed.item(Int32.self))
        self.seedHidden = seedRow
        self.pending = [first]
        promptPrefillTime = Date().timeIntervalSince(t0)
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

    private mutating func speculateRound() {
        if let maxTokens, tokenCount >= maxTokens { return }
        rounds += 1
        let roundStart = Date()
        // oMLX's controller: depth 0 means "this round is a plain one-token step",
        // which is how a model whose L=1 -> L=2 verify jump dominates ends up
        // parking on standard decoding instead of speculating at a loss.
        // oMLX's controller: depth 0 means "this round is a plain one-token step".
        // Drafting nothing gives exactly that - the verify forward runs on the
        // single kept row and the bonus token is the step's own output.
        let effectiveDepth = depthController?.current ?? depth

        // 1. Drafts: the seed, then chained on the head's own hidden. Each chained
        //    pair (head hidden, draft) is appended to the head cache.
        var drafts: [Int] = effectiveDepth > 0 ? [seedToken] : []
        var h = seedHidden
        var chained = 0
        while drafts.count < effectiveDepth {
            let out = model.mtpForward(
                tokenEmbed: model.mtpEmbed(MLXArray([Int32(drafts.last!)]).reshaped(1, 1)),
                hidden: h, cache: headCache)
            let d = argMax(model.mtpLmHead(out)[0..., -1, 0...], axis: -1)
            eval(d, out)
            h = out
            chained += 1
            draftCalls += 1
            drafts.append(Int(d.item(Int32.self)))
        }
        drafted += drafts.count

        // 2. Verify [last, drafts...] in one trunk forward, after snapshotting the
        //    recurrent slots the forward will overwrite.
        let snapshot = recurrentSnapshot()
        let verifyIds = MLXArray(([lastToken] + drafts).map { Int32($0) }).reshaped(1, drafts.count + 1)
        let step = model.mtpHiddenAndLogits(verifyIds, cache: mainCache)
        eval(step.logits, step.hidden)
        targetCalls += 1

        var acceptedCount = 0
        var bonus = 0
        for i in 0 ... drafts.count {
            var row = step.logits[0..., i, 0...]
            if let p = processor { row = p.process(logits: row) }
            let t = Int(argMax(row, axis: -1).item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(t)))
            if i < drafts.count, t == drafts[i] {
                acceptedCount += 1
            } else {
                bonus = t
                break
            }
        }
        accepted += acceptedCount
        pending = Array(drafts.prefix(acceptedCount)) + [bonus]

        // 3. Partial accept: roll the trunk back to before the verify and replay
        //    the kept prefix [last, accepted drafts] so its caches end there.
        let replayed = acceptedCount < drafts.count
        if replayed {
            rollBack(to: snapshot, trim: drafts.count + 1)
            let kept = [lastToken] + drafts.prefix(acceptedCount)
            let replay = model.mtpHiddenAndLogits(
                MLXArray(kept.map { Int32($0) }).reshaped(1, kept.count), cache: mainCache)
            eval(mainCache.flatMap { $0.innerState() })
            _ = replay
            targetCalls += 1
        }

        // 4. Head cache: chained pairs for accepted drafts stay; the rest go.
        //    Then feed (verify hidden, token) for accepted drafts not yet cached
        //    and for the bonus.
        let keepChained = Swift.min(acceptedCount, chained)
        if chained > keepChained {
            for c in headCache { _ = c.trim(chained - keepChained) }
        }
        var tokens: [Int32] = []
        var rows: [MLXArray] = []
        if keepChained < acceptedCount {
            for i in keepChained ..< acceptedCount {
                tokens.append(Int32(drafts[i]))
                rows.append(step.hidden[0..., i ..< (i + 1), 0...])
            }
        }
        tokens.append(Int32(bonus))
        rows.append(step.hidden[0..., acceptedCount ..< (acceptedCount + 1), 0...])
        let out = model.mtpForward(
            tokenEmbed: model.mtpEmbed(MLXArray(tokens).reshaped(1, tokens.count)),
            hidden: concatenated(rows, axis: 1), cache: headCache)
        let seedRow = out[0..., (-1)..., 0...]
        let seed = argMax(model.mtpLmHead(seedRow)[0..., -1, 0...], axis: -1)
        eval(seed, seedRow)
        draftCalls += 1
        seedToken = Int(seed.item(Int32.self))
        seedHidden = seedRow
        lastToken = bonus
        depthController?.observe(
            used: drafts.count, accepted: acceptedCount,
            cycleMs: Date().timeIntervalSince(roundStart) * 1000)
        if depthController?.shouldExit == true { depthController = nil }
        Self.trace?(acceptedCount, drafts.count, replayed)
    }

    /// State of every recurrent slot (GatedDeltaNet conv/ssm, PLE conv/history).
    /// MLX arrays are immutable values, so holding the references is the copy.
    private func recurrentSnapshot() -> [Int: ([MLXArray], Int)] {
        var saved: [Int: ([MLXArray], Int)] = [:]
        for (i, c) in mainCache.enumerated() where c is ArraysCache {
            saved[i] = (c.state, c.offset)
        }
        return saved
    }

    /// Restore recurrent slots and trim `trim` tokens off the attention caches.
    private mutating func rollBack(to snapshot: [Int: ([MLXArray], Int)], trim: Int) {
        for (i, c) in mainCache.enumerated() {
            if let (state, offset) = snapshot[i], let arrays = c as? ArraysCache {
                arrays.state = state
                arrays.offset = offset
            } else {
                _ = c.trim(trim)
            }
        }
    }
}
