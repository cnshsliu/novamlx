import Foundation

/// Port of oMLX's `_DepthController`
/// (`omlx/patches/mlx_lm_mtp/batch_generator.py`, Apache-2.0,
/// https://github.com/jundot/omlx).
///
/// Native MTP depth is not a constant: prose accepts ~59% at depth 1 and drops
/// to 41% at depth 2 on Qwen4-35B-A3B, while code accepts 81% at depth 2. The
/// controller picks the drafts-per-round from two running estimates:
///
/// - **acceptance** `p[j]`: a token-domain EMA (`ALPHA`) of "did the round accept
///   past position j", which follows content and not machine load;
/// - **cycle time** `t[d]`: a wall-clock-domain EMA (`TAU_MS`) of what a round
///   that drafted `d` tokens actually cost, which follows load, context length
///   and thermals. An unmeasured depth is interpolated with the measured slope
///   between the cheapest and dearest measured depth, so the marginal row cost
///   self-calibrates to this model × chip × context instead of a constant.
///
/// A depth's score is `expected tokens per round / estimated round time`;
/// `HYSTERESIS` stops the choice from thrashing, and a bounded-staleness probe
/// (never more than `PROBE_DUTY` of cycles) re-measures rivals so a stale
/// estimate cannot lock the choice in. Depth 0 is a plain one-token step: it is
/// measured through the same machinery so a model whose `L=1 -> L=2` verify cost
/// jumps can park on plain decoding instead of speculating at a loss, and a
/// sustained losing streak hands the sequence back (`shouldExit`).
///
/// Deliberate deviations from oMLX, all recorded here rather than hidden:
/// - the `EXIT_MARGIN` / loop-tax re-arm logic (`_arm_std_tax_probe`,
///   `_park_mtp_to_standard`) is not ported. NovaMLX's Qwen4 MTP path does not
///   re-enter the standard generator mid-request, so there is nothing to hand
///   back to; `shouldExit` reports the losing verdict and the caller stops
///   speculating for the rest of the request.
/// - `time_sample` (the keepalive-refold exclusion) has no counterpart because
///   the Qwen4 head loop has no such maintenance cycles.
public struct MTPDepthController {
    // oMLX constants.
    static let alpha = 0.08
    static let tauMs = 400.0
    static let probePeriodMs = 1000.0
    static let probePeriodMaxMs = 5000.0
    static let probeLen = 4
    static let probeDuty = 0.15
    static let probeMargin = 1.15
    static let spikeRatio = 2.0
    static let spikeDamp = 0.25
    static let marginalMs = 7.0
    static let hysteresis = 1.03
    static let exitStreak = 16
    static let exitConfirm = 16

    public let maxDepth: Int
    private(set) public var current: Int

    /// `p[j]`: probability the round accepted past draft position j. nil = not
    /// reached yet, which borrows the estimate of the position before it.
    private var p: [Double?]
    private var t: [Int: Double] = [:]
    private var tAge: [Int: Double] = [:]
    private var cycles = 0
    private var probeLeft = 0
    private var exitStreakCount = 0
    private var streakSpeculative = 0
    private var msProbe = 0.0
    private var msExplore = 0.0
    /// Warmup sweep: measure each depth once (max..1), then depth 0 three times.
    private var warmup: [Int]

    public init(maxDepth: Int, seed: MTPDepthController? = nil) {
        let depth = max(1, maxDepth)
        self.maxDepth = depth
        self.current = depth
        self.p = [0.6] + Array(repeating: nil, count: depth - 1)
        var sweep = Array(stride(from: depth, through: 1, by: -1))
        if depth > 1 { sweep += [0, 0, 0] }
        self.warmup = sweep
        if let seed, !seed.t.isEmpty { adopt(from: seed) }
    }

    /// Reuse a previous request's estimates, then remeasure the costs.
    private mutating func adopt(from seed: MTPDepthController) {
        for j in 0 ..< min(maxDepth, seed.p.count) { p[j] = seed.p[j] }
        t = seed.t.filter { $0.key <= maxDepth }
        tAge = t.mapValues { _ in .infinity }
    }

    /// `used` = drafts actually run this round (0 = plain step), `accepted` =
    /// draft tokens the target verified, `cycleMs` = the round's wall time.
    public mutating func observe(used: Int, accepted: Int, cycleMs: Double) {
        cycles += 1
        let used = min(max(0, used), maxDepth)
        let accepted = min(max(0, accepted), used)
        for j in 0 ..< used {
            if p[j] == nil { p[j] = pEff(j) }
            let hit = j < accepted ? 1.0 : 0.0
            p[j] = (1.0 - Self.alpha) * p[j]! + Self.alpha * hit
            if j >= accepted { break }
        }
        let cycle = max(0.0, cycleMs)
        updateTime(used: used, cycleMs: cycle)
        for key in tAge.keys { tAge[key] = (tAge[key] ?? 0) + cycle }
        tAge[used] = 0
        msProbe += cycle
        msExplore += cycle

        if speculationLosing() {
            exitStreakCount += 1
            if used > 0 { streakSpeculative += 1 }
        } else {
            exitStreakCount = 0
            streakSpeculative = 0
        }

        if !warmup.isEmpty {
            warmup.removeFirst()
            if !warmup.isEmpty {
                current = warmup[0]
                return
            }
            current = best()
            msProbe = 0
            return
        }

        // Confirm a losing verdict before it can end speculation (EXIT_CONFIRM).
        if probeLeft == 0, exitStreakCount >= Self.exitStreak,
            streakSpeculative < Self.exitConfirm
        {
            current = (1 ... maxDepth).max { a, b in score(a) < score(b) } ?? 1
            probeLeft = Self.exitConfirm - streakSpeculative
            msProbe = 0
            return
        }

        if probeLeft > 0 {
            probeLeft -= 1
            if probeLeft == 0 {
                current = best()
                msProbe = 0
            }
            return
        }

        current = best()
        guard maxDepth > 1 else { return }
        let period = max(Self.probePeriodMs, Double(Self.probeLen) * cycle / Self.probeDuty)
        guard msProbe >= period else { return }
        let exploreDue = msExplore >= max(Self.probePeriodMaxMs, 2 * period)
        let target = exploreDue ? mostStale() : bestRival()
        if let target {
            current = target
            probeLeft = Self.probeLen
            msProbe = 0
            if exploreDue { msExplore = 0 }
        }
    }

    /// A sustained "speculation loses" verdict: the caller stops drafting and
    /// decodes the rest of the request one token at a time.
    public var shouldExit: Bool {
        exitStreakCount >= Self.exitStreak && streakSpeculative >= Self.exitConfirm
    }

    // MARK: - Estimates

    private mutating func updateTime(used: Int, cycleMs: Double) {
        guard let prev = t[used], tAge[used] != .infinity else {
            t[used] = cycleMs
            return
        }
        if !warmup.isEmpty {
            // Early samples include first-run warm-up work; keep the fastest.
            t[used] = min(prev, cycleMs)
            return
        }
        // oMLX keeps this a per-cycle EMA on purpose: age-weighted updates let a
        // single noisy probe cycle (±10%) flip the decision, which measured worse.
        var a = 1.0 - exp(-cycleMs / Self.tauMs)
        if cycleMs > Self.spikeRatio * prev { a *= Self.spikeDamp }
        t[used] = (1.0 - a) * prev + a * cycleMs
    }

    /// Measured cost of one extra verify row (the slope between the cheapest and
    /// the dearest measured depth), falling back to oMLX's prior.
    public var marginalEst: Double {
        if t.count >= 2 {
            let depths = t.keys.sorted()
            let lo = depths[0], hi = depths[depths.count - 1]
            if hi > lo {
                let slope = (t[hi]! - t[lo]!) / Double(hi - lo)
                if slope > 0 { return slope }
            }
        }
        return Self.marginalMs
    }

    func tEst(_ d: Int) -> Double {
        if let v = t[d] { return v }
        if t.isEmpty { return 30.0 + Self.marginalMs * Double(d) }
        if d == 0 {
            // Conservative: the cheapest measured cycle. An unmeasured baseline
            // must not hijack probes.
            return t.values.min()!
        }
        let ref = t.keys.min { abs($0 - d) > abs($1 - d) } ?? d
        return max(1e-3, t[ref]! + marginalEst * Double(d - ref))
    }

    func pEff(_ j: Int) -> Double {
        var j = j
        while j > 0, p[j] == nil { j -= 1 }
        return p[j] ?? 0.6
    }

    /// Expected tokens emitted per round (1 target token + accepted drafts) over
    /// the estimated round time.
    public func score(_ d: Int) -> Double {
        var expected = 1.0
        var run = 1.0
        for j in 0 ..< d {
            run *= pEff(j)
            expected += run
        }
        return expected / max(1e-6, tEst(d))
    }

    private func speculationLosing() -> Bool {
        guard warmup.isEmpty, t[0] != nil else { return false }
        let base = score(0)
        guard base > 0 else { return false }
        let bestSpec = (1 ... maxDepth).map { score($0) }.max() ?? 0.0
        return bestSpec < base * Self.probeMargin
    }

    private func best() -> Int {
        guard maxDepth > 1 else { return 1 }
        let chosen = (1 ... maxDepth).max { a, b in score(a) < score(b) } ?? 1
        // HYSTERESIS: move only for a >3% score gain over the current choice.
        guard current >= 1, current != chosen, t[current] != nil else { return chosen }
        return score(chosen) > score(current) * Self.hysteresis ? chosen : current
    }

    /// The measured depth whose estimate is oldest, for a staleness probe.
    private func mostStale() -> Int? {
        let ages = tAge.filter { $0.key != current }
        return ages.max { $0.value < $1.value }?.key
    }

    /// A rival within `PROBE_MARGIN` of the current score: worth re-measuring.
    private func bestRival() -> Int? {
        let base = current >= 1 ? score(current) : 0
        let rivals = (1 ... maxDepth).filter { $0 != current && score($0) * Self.probeMargin > base }
        return rivals.max { a, b in score(a) < score(b) }
    }

    /// Ages of the measured costs, for tests and the trace line.
    public var tAgeValues: [Double] { Array(tAge.values) }

    public func describe() -> String {
        let times = t.keys.sorted().map { "t[\($0)]=\(String(format: "%.1f", t[$0]!))" }
        return "depth=\(current) cycles=\(cycles) "
            + times.joined(separator: " ") + " p="
            + p.compactMap { $0.map { String(format: "%.2f", $0) } ?? "-" }.joined(separator: ",")
            + (shouldExit ? " EXIT" : "")
    }
}
