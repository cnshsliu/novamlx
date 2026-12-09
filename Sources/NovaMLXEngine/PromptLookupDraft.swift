import Foundation
import NovaMLXCore

/// Prompt-lookup drafting for speculative decode (oMLX `context_copy`).
///
/// When the text being written repeats something already in the context (a file
/// being edited, quoted code, a table), the tokens that followed the earlier
/// occurrence are a better draft than any learned drafter. This finds the
/// longest earlier match of the context tail and proposes the tokens after it.
/// The target verifies every draft, so greedy output is unchanged; only the
/// number of tokens per verify round changes.
///
/// Port of oMLX `patches/mlx_lm_mtp/context_copy.py` (Apache-2.0), which follows
/// TensorFold's `SuffixLookupProposer` (MIT): a 3-gram index over prompt +
/// generated tokens, the longest backward match up to 64 tokens (newest
/// occurrence wins ties), copies need a 12-token match, only the 32 most recent
/// occurrences are compared, and copies pause after several zero-accept rounds.
public struct PromptLookupDraft {
    /// Tokens one copy proposes (a narrow block).
    static let narrowCopy = 7
    /// Tokens a verbatim run may propose when the target verifies wide blocks.
    static let maxCopy = 15
    static let maxMatch = 64
    static let enterMatch = 12
    static let minCopy = 2
    static let candidates = 32
    static let missesBeforeQuiet = 4
    static let quietCycles = 8

    private var ids: [Int] = []
    /// 3-gram key to the end positions seen so far (ascending).
    private var recent: [Int64: [Int]] = [:]
    private var misses = 0
    private var quiet = 0
    private var wide = false
    /// The target verifies 16-row windows, so a verbatim copy may run past the
    /// drafter's block (oMLX `wide_after_one_window`).
    let wideWindow: Bool

    public init(wideWindow: Bool = true) {
        self.wideWindow = wideWindow
    }

    private static func key(_ a: Int, _ b: Int, _ c: Int) -> Int64 {
        (Int64(a) << 40) | (Int64(b) << 20) | Int64(c)
    }

    /// Start a request from its prompt tokens.
    public mutating func reset(prompt: [Int]) {
        ids = prompt
        recent.removeAll(keepingCapacity: true)
        misses = 0
        quiet = 0
        wide = false
        guard prompt.count >= 3 else { return }
        for end in 2 ..< prompt.count {
            recent[Self.key(prompt[end - 2], prompt[end - 1], prompt[end]), default: []].append(end)
        }
    }

    /// Index the tokens the last round committed.
    public mutating func extend(committed: [Int]) {
        for token in committed {
            ids.append(token)
            let end = ids.count - 1
            guard end >= 2 else { continue }
            recent[Self.key(ids[end - 2], ids[end - 1], token), default: []].append(end)
        }
    }

    /// Tokens that followed the longest earlier match of the tail, or empty.
    public mutating func propose(limit: Int) -> [Int] {
        if quiet > 0 {
            quiet -= 1
            return []
        }
        let n = ids.count
        guard limit >= Self.minCopy, n > Self.enterMatch else { return [] }
        let tail = n - 1
        let k = Self.key(ids[tail - 2], ids[tail - 1], ids[tail])
        // Newest first; the tail's own entry is skipped by `end >= tail`.
        let candidates = Array((recent[k] ?? []).suffix(Self.candidates).reversed())
        var bestEnd = -1
        var bestLen = 0
        for end in candidates.prefix(Self.candidates) {
            if end >= tail { continue }
            var length = 3
            let cap = min(Self.maxMatch, end + 1)
            while length < cap, ids[end - length] == ids[tail - length] {
                length += 1
            }
            if length > bestLen {
                bestEnd = end
                bestLen = length
                if length == Self.maxMatch { break }
            }
        }
        guard bestLen >= Self.enterMatch, bestEnd >= 0 else { return [] }
        let verbatim = wideWindow && wide && bestLen >= Self.maxCopy + 1
        let take = min(limit, verbatim ? Self.maxCopy : Self.narrowCopy)
        let start = bestEnd + 1
        guard start < ids.count else { return [] }
        let copied = Array(ids[start ..< min(start + take, ids.count)])
        return copied.count >= Self.minCopy ? copied : []
    }

    /// Allow a wide copy after one accepted whole; pause after several rounds
    /// whose first token missed.
    public mutating func observe(accepted: Int, drafted: Int) {
        wide = drafted > 0 && accepted == drafted
        if accepted > 0 {
            misses = 0
            return
        }
        misses += 1
        if misses >= Self.missesBeforeQuiet {
            misses = 0
            quiet = Self.quietCycles
        }
    }

    /// True when the last commit was a full accept (wide copy allowed).
    public var lastCopiedWholeBlock: Bool { wide }
}
