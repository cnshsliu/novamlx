import Foundation
import Testing
@testable import NovaMLXEngine

@Suite("SharedControlTokenLogic streaming filter")
struct SharedControlTokenLogicTests {
    @Test("150 patterns x 3000 plain chunks stay fast and a straddling token stops")
    func windowedScanRegression() {
        var patterns = (0..<147).map { "<|reserved_\($0)|>" }
        patterns.append(contentsOf: ["<|user|>", "<|assistant|>", "<|end_of_text|>"])
        var accumulated = ""
        var yieldedCount = 0
        let started = Date()

        for i in 0..<3000 {
            let (text, shouldStop) = SharedControlTokenLogic.filterControlInChunk(
                "token\(i) ",
                accumulated: &accumulated,
                yieldedCount: &yieldedCount,
                patterns: patterns
            )
            #expect(!shouldStop)
            #expect(text.hasPrefix("token"))
        }

        let elapsed = Date().timeIntervalSince(started)
        #expect(elapsed < 1.0, "shared filter regressed: \(elapsed)s for 3000 chunks")

        let (head, stopHead) = SharedControlTokenLogic.filterControlInChunk(
            " tail<|end_of",
            accumulated: &accumulated,
            yieldedCount: &yieldedCount,
            patterns: patterns
        )
        #expect(!stopHead)
        #expect(head == " tail")

        let (tail, stopTail) = SharedControlTokenLogic.filterControlInChunk(
            "_text|>junk",
            accumulated: &accumulated,
            yieldedCount: &yieldedCount,
            patterns: patterns
        )
        #expect(stopTail)
        #expect(tail.isEmpty)
    }

    @Test("Thinking phase markers remain pass-through text")
    func thinkingMarkersDoNotStop() {
        var accumulated = ""
        var yieldedCount = 0
        let (text, shouldStop) = SharedControlTokenLogic.filterControlInChunk(
            "before</think>after",
            accumulated: &accumulated,
            yieldedCount: &yieldedCount,
            patterns: ["</think>", "<|im_end|>"]
        )

        #expect(!shouldStop)
        #expect(text == "before</think>after")
    }
}
