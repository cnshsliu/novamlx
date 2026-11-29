import Foundation
import MLX
import MLXLMCommon
import NovaMLXCore

/// Composes up to four LogitProcessors into a single chain.
///
/// **Process order:** `penalty → grammar → turnStop → thinkingBudget`
///
///  1. **penalty** modifies logits in place (repetition/freq/presence) — it
///     never masks, so its result is a strictly-monotonic perturbation of the
///     input distribution.
///  2. **grammar** (JSON / Schema / GBNF / Regex) masks logits to its allowed
///     vocabulary subset. May force EOS via mask.
///  3. **turnStop** masks to EOS-only when a turn separator string is observed
///     in the decoded output (works regardless of whether the model emits its
///     configured EOS token id).
///  4. **thinkingBudget** masks to close-marker-only when the configured
///     thinking budget is exhausted and the model has not yet emitted a
///     close-marker token. Placed LAST so its mask overrides any prior
///     constraint — when the budget fires, "emit close marker now" wins
///     unconditionally. In production we ensure budget is only built when
///     grammar is absent, so the override is benign.
///
/// All four slots are optional. Caller must ensure at least one is non-nil
/// (otherwise compose() returns nil — see the convenience builder below).
public final class ComposedLogitProcessor: LogitProcessor, @unchecked Sendable {
    private var grammarProcessor: (any LogitProcessor)?
    private var penaltyProcessor: (any LogitProcessor)?
    private var turnStopProcessor: (any LogitProcessor)?
    private var thinkingBudgetProcessor: (any LogitProcessor)?

    public init(
        grammarProcessor: any LogitProcessor,
        penaltyProcessor: (any LogitProcessor)?,
        turnStopProcessor: (any LogitProcessor)? = nil,
        thinkingBudgetProcessor: (any LogitProcessor)? = nil
    ) {
        self.grammarProcessor = grammarProcessor
        self.penaltyProcessor = penaltyProcessor
        self.turnStopProcessor = turnStopProcessor
        self.thinkingBudgetProcessor = thinkingBudgetProcessor
    }

    /// Designated initializer accepting an optional grammar slot. Used when
    /// the chain consists of `penalty + turnStop + thinkingBudget` only
    /// (no grammar / JSON / schema constraint).
    public init(
        grammarProcessor: (any LogitProcessor)?,
        penaltyProcessor: (any LogitProcessor)?,
        turnStopProcessor: (any LogitProcessor)?,
        thinkingBudgetProcessor: (any LogitProcessor)?,
        _ allowAllNil: Bool = false
    ) {
        precondition(
            allowAllNil
                || grammarProcessor != nil
                || penaltyProcessor != nil
                || turnStopProcessor != nil
                || thinkingBudgetProcessor != nil,
            "ComposedLogitProcessor: at least one slot must be non-nil"
        )
        self.grammarProcessor = grammarProcessor
        self.penaltyProcessor = penaltyProcessor
        self.turnStopProcessor = turnStopProcessor
        self.thinkingBudgetProcessor = thinkingBudgetProcessor
    }

    /// Convenience builder — flattens trivially-empty chains.
    /// - If exactly one slot is non-nil, returns that slot directly (avoids
    ///   the per-call allocation overhead of the composed wrapper).
    /// - If all slots are nil, returns nil.
    /// - Otherwise returns a `ComposedLogitProcessor` with all non-nil slots.
    public static func compose(
        grammar: (any LogitProcessor)? = nil,
        penalty: (any LogitProcessor)? = nil,
        turnStop: (any LogitProcessor)? = nil,
        thinkingBudget: (any LogitProcessor)? = nil
    ) -> (any LogitProcessor)? {
        let nonNil = [grammar, penalty, turnStop, thinkingBudget].compactMap { $0 }
        if nonNil.isEmpty { return nil }
        if nonNil.count == 1 { return nonNil[0] }
        return ComposedLogitProcessor(
            grammarProcessor: grammar,
            penaltyProcessor: penalty,
            turnStopProcessor: turnStop,
            thinkingBudgetProcessor: thinkingBudget
        )
    }

    /// The grammar slot is the flint structural mask, not JSON / regex / GBNF.
    var appliesFlintStructuralGrammar: Bool {
        grammarProcessor is FlintGrammarLogitProcessor
    }

    /// Resident greedy packets are safe only while every slot is a no-op on
    /// the next sample. A penalty or grammar slot rewrites logits on every
    /// step. Turn-stop and thinking-budget masks turn on only after a trigger.
    var blocksResidentPacket: Bool {
        if grammarProcessor != nil || penaltyProcessor != nil { return true }
        if let turn = turnStopProcessor {
            guard let turn = turn as? TurnStopProcessor, !turn.isConstraining else { return true }
        }
        if let budget = thinkingBudgetProcessor {
            guard let budget = budget as? ThinkingBudgetProcessor, !budget.isConstraining else {
                return true
            }
        }
        return false
    }

    public func prompt(_ prompt: MLXArray) {
        grammarProcessor?.prompt(prompt)
        penaltyProcessor?.prompt(prompt)
        turnStopProcessor?.prompt(prompt)
        thinkingBudgetProcessor?.prompt(prompt)
    }

    public func process(logits: MLXArray) -> MLXArray {
        var result = penaltyProcessor?.process(logits: logits) ?? logits
        result = grammarProcessor?.process(logits: result) ?? result
        result = turnStopProcessor?.process(logits: result) ?? result
        result = thinkingBudgetProcessor?.process(logits: result) ?? result
        return result
    }

    // Opt-in per-slot didSample timing (NOVAMLX_TOKEN_PROFILE=1), logged every 64 tokens.
    private static let profileEnabled = ProcessInfo.processInfo.environment["NOVAMLX_TOKEN_PROFILE"] == "1"
    private var slotMs = [String: Double]()
    private var slotCount = 0

    public func didSample(token: MLXArray) {
        guard Self.profileEnabled else {
            grammarProcessor?.didSample(token: token)
            penaltyProcessor?.didSample(token: token)
            turnStopProcessor?.didSample(token: token)
            thinkingBudgetProcessor?.didSample(token: token)
            return
        }
        var t = DispatchTime.now()
        func lap(_ name: String) {
            let n = DispatchTime.now()
            slotMs[name, default: 0] += Double(n.uptimeNanoseconds - t.uptimeNanoseconds) / 1e6
            t = n
        }
        grammarProcessor?.didSample(token: token)
        lap("grammar")
        penaltyProcessor?.didSample(token: token)
        lap("penalty")
        turnStopProcessor?.didSample(token: token)
        lap("turnStop(\(type(of: turnStopProcessor as Any)))")
        thinkingBudgetProcessor?.didSample(token: token)
        lap("thinkingBudget")
        slotCount += 1
        if slotCount == 64 {
            let parts = slotMs.sorted { $0.value > $1.value }
                .map { String(format: "%@ %.2f ms", $0.key, $0.value / 64) }
                .joined(separator: ", ")
            FileHandle.standardError.write(Data("[DidSampleProfile] per token: \(parts)\n".utf8))
            slotMs.removeAll()
            slotCount = 0
        }
    }
}
