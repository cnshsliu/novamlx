import Foundation
import Testing

@testable import NovaMLXEngine

/// oMLX's `_DepthController` port. Synthetic rounds with a known cost/acceptance
/// shape, so the expected choice is derivable rather than tuned.
@Suite(.serialized)
struct MTPDepthControllerTests {
    /// Drive `rounds` cycles: `accepted(used)` returns the verified drafts and
    /// `cycleMs(used)` the round's wall time.
    private static func run(
        maxDepth: Int, rounds: Int, accepted: (Int) -> Int, cycleMs: (Int) -> Double
    ) -> MTPDepthController {
        var controller = MTPDepthController(maxDepth: maxDepth)
        var last = maxDepth
        for _ in 0 ..< rounds {
            let used = controller.current
            controller.observe(
                used: used, accepted: accepted(used), cycleMs: cycleMs(used) + Double(last) * 0.01)
            last = used
        }
        return controller
    }

    @Test("warmup measures every depth once, deepest first, then the plain step")
    func warmupSweep() {
        var controller = MTPDepthController(maxDepth: 3)
        var seen: [Int] = []
        for _ in 0 ..< 6 {
            seen.append(controller.current)
            controller.observe(used: controller.current, accepted: 0, cycleMs: 20)
        }
        #expect(seen == [3, 2, 1, 0, 0, 0])
    }

    @Test("acceptance that holds at depth 2 wins when the row cost is small")
    func predictableContentChoosesDepth2() {
        // Base step 8 ms, +1 ms per extra verify row: cheap. The round accepts
        // both drafts (code-like), so depth 2 emits 3 tokens for 10 ms.
        let c = Self.run(
            maxDepth: 3, rounds: 400,
            accepted: { used in used },
            cycleMs: { used in 8.0 + Double(used) }
        )
        #expect(c.current == 3)
        #expect(!c.shouldExit)
    }

    @Test("acceptance that collapses after the first draft settles at depth 1")
    func proseContentSettlesShallow() {
        // Only the first draft ever survives, and each extra row costs 4 ms: the
        // second and third drafts are paid for and thrown away.
        let c = Self.run(
            maxDepth: 3, rounds: 400,
            accepted: { used in min(used, 1) },
            cycleMs: { used in 8.0 + 4.0 * Double(used) }
        )
        #expect(c.current == 1)
        #expect(!c.shouldExit)
    }

    @Test("a model where every speculative depth loses reports the exit verdict")
    func speculationLosingExits() {
        // The verify step is so expensive per row that a plain step wins by more
        // than EXIT_MARGIN over a long streak (oMLX's gemma4-26B case).
        let c = Self.run(
            maxDepth: 2, rounds: 400,
            accepted: { _ in 0 },
            cycleMs: { used in 6.0 + 30.0 * Double(used) }
        )
        #expect(c.shouldExit)
    }

    @Test("a fresh controller reuses a seeded request's acceptance, not its costs")
    func seedAdoption() {
        var first = MTPDepthController(maxDepth: 2)
        for _ in 0 ..< 40 {
            first.observe(used: first.current, accepted: first.current, cycleMs: 12)
        }
        let second = MTPDepthController(maxDepth: 2, seed: first)
        // Estimates carried over...
        #expect(second.pEff(0) == first.pEff(0))
        // ...but the inherited t[] is marked stale, so the warmup remeasures it.
        #expect(second.tAgeValues.contains(.infinity))
    }
}
