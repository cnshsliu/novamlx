import Foundation
import Testing
@testable import NovaMLXEngine

/// The app route onto `Qwen4MtpTokenIterator` (`openDecodeIterator`). The head
/// itself is covered in-process by `Qwen4MtpDecodeTests` (NOVA_Q4_MTP=1).
@Suite("Qwen4 native MTP routing")
struct Qwen4MtpRoutingTests {
    private static func route(
        headPresent: Bool = true,
        cacheRollbackSafe: Bool = true,
        temperature: Float = 0,
        hasGrammar: Bool = false,
        optIn: Bool = true,
        switchOff: Bool = false
    ) -> Qwen4MtpRouting.Decision {
        Qwen4MtpRouting.decide(
            headPresent: headPresent, cacheRollbackSafe: cacheRollbackSafe,
            temperature: temperature, hasGrammar: hasGrammar,
            optIn: optIn, switchOff: switchOff)
    }

    @Test("Greedy text request that opts in uses the head")
    func optedInGreedyText() {
        #expect(Self.route().enabled)
    }

    @Test("Off by default: an unset switch stays on plain decode")
    func notRequestedStaysSerial() {
        let d = Self.route(optIn: false)
        #expect(!d.enabled)
        #expect(d.reason?.contains("opt-in") == true)
    }

    @Test("Switch off wins, checkpoint without head stays serial")
    func offAndMissingHead() {
        #expect(!Self.route(switchOff: true).enabled)
        let noHead = Self.route(headPresent: false)
        #expect(!noHead.enabled)
        #expect(noHead.reason == "checkpoint has no MTP head")
    }

    @Test("Sampling, grammar and a cache that cannot roll back stay serial")
    func unsafeRequestsStaySerial() {
        #expect(!Self.route(temperature: 0.7).enabled)
        #expect(!Self.route(hasGrammar: true).enabled)
        #expect(!Self.route(cacheRollbackSafe: false).enabled)
    }

    @Test("App drafts at depth 2 unless the env overrides it")
    func defaultDepthIsTwo() {
        // The test process does not set NOVAMLX_QWEN4_MTP_DEPTH.
        #expect(ProcessInfo.processInfo.environment["NOVAMLX_QWEN4_MTP_DEPTH"] == nil)
        #expect(Qwen4MtpTokenIterator.defaultDepth == 2)
    }
}
