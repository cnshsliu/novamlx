import Testing
import Foundation
@testable import NovaMLXEngine

@Suite("Stop pattern scanner")
struct StopPatternScannerTests {
    private let controlTokens = (0..<800).map { "<|reserved_token_\($0)|>" }
        + ["<|startoftext|>", "<|endoftext|>", "<|role_end|>", "<role>", "</role>", "<think>", "</think>", "<tool_call>", "</tool_call>"]

    @Test("finds a control token at the start, middle and end of the window")
    func findsTokens() {
        let scanner = StopPatternScanner(patterns: controlTokens)
        #expect(scanner.containsMatch(in: "<|endoftext|>plain text"))
        #expect(scanner.containsMatch(in: "some text <|role_end|> more text"))
        #expect(scanner.containsMatch(in: "the model emitted </think>"))
        #expect(!scanner.containsMatch(in: "a plain answer without control tokens"))
        #expect(!scanner.containsMatch(in: "<|reserved_token_7><|reserved_token_"))  // truncated, not a token
        #expect(scanner.containsMatch(in: "<|reserved_token_7|><|reserved_token_80|>"))
    }

    @Test("same first byte and prefix tokens do not shadow each other")
    func prefixTokens() {
        let scanner = StopPatternScanner(patterns: ["<|endoftext|>", "<|end", "<|endoftext|><|im_end|>", "ab", "abc"])
        #expect(scanner.containsMatch(in: "x<|end"))  // the short pattern itself
        #expect(scanner.containsMatch(in: "x<|endoftext|>y"))
        #expect(!StopPatternScanner(patterns: ["<|endoftext|>"]).containsMatch(in: "x<|endoftex"))
        #expect(scanner.containsMatch(in: "zab"))
        #expect(!scanner.containsMatch(in: "ac"))
    }

    @Test("regular-expression patterns are still evaluated as regexes")
    func regexPatterns() {
        let scanner = StopPatternScanner(patterns: ["(?m)^\\s*user\\s*\\n", "(?m)^\\s*assistant\\s*\\n"])
        #expect(scanner.containsMatch(in: "answer\n   user \nnext"))
        #expect(scanner.containsMatch(in: "answer\nassistant\nnext"))
        #expect(!scanner.containsMatch(in: "the user wrote\n"))
        #expect(scanner.literalCount == 0)
    }

    @Test("empty pattern list never matches; empty text never matches")
    func empties() {
        #expect(!StopPatternScanner(patterns: []).containsMatch(in: "anything <|endoftext|>"))
        #expect(!StopPatternScanner(patterns: controlTokens).containsMatch(in: ""))
    }

    @Test("824 control tokens over a 512-character window cost well under a millisecond")
    func scanCost() {
        let scanner = StopPatternScanner(patterns: controlTokens)
        let text = String(((1...200).map(String.init).joined(separator: "\n") + " The lighthouse keeper counted every step.").suffix(512))
        var hits = 0
        let t0 = DispatchTime.now()
        for _ in 0..<200 where scanner.containsMatch(in: text) { hits += 1 }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 / 200
        #expect(hits == 0)
        #expect(ms < 1.0, "byte-level scan took \(ms) ms; String.contains took ~8.5 ms")
    }
}
