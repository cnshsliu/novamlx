import Foundation

/// Literal multi-pattern search over generated text, for the per-token stop-string scan.
///
/// `TurnStopProcessor` checks every decoded token against every control token the
/// model knows (824 for Ling-3.x). `String.contains` per pattern is a Unicode-aware
/// search and cost ~8.5 ms per token on a 512-character window — a quarter of the
/// whole decode step. Every control token is an ASCII literal, so this scans the
/// UTF-8 bytes once, bucketing the patterns by their first byte; the same check
/// takes a few microseconds. Non-literal patterns (regular expressions, "(?…")
/// are kept apart and still evaluated with `NSRegularExpression`.
struct StopPatternScanner: Sendable {
    private var buckets = [UInt8: [[UInt8]]]()
    private let regexes: [NSRegularExpression]
    private(set) var literalCount = 0

    init(patterns: [String]) {
        var regexes: [NSRegularExpression] = []
        for pattern in patterns {
            if pattern.hasPrefix("(?"), let regex = try? NSRegularExpression(pattern: pattern) {
                regexes.append(regex)
                continue
            }
            let bytes = Array(pattern.utf8)
            guard let first = bytes.first else { continue }
            buckets[first, default: []].append(bytes)
            literalCount += 1
        }
        self.regexes = regexes
    }

    /// Whether any pattern occurs in `text`. Literal patterns are matched on UTF-8
    /// bytes, which is exact for ASCII patterns; a multi-byte pattern is matched
    /// byte-for-byte too, so it only ever hits on the same UTF-8 sequence.
    func containsMatch(in text: some StringProtocol) -> Bool {
        containsMatch(in: Array(text.utf8))
    }

    func containsMatch(in bytes: [UInt8]) -> Bool {
        if literalCount > 0 {
            for (index, byte) in bytes.enumerated() {
                guard let candidates = buckets[byte] else { continue }
                let remaining = bytes.count - index
                for pattern in candidates where pattern.count <= remaining {
                    var match = true
                    for offset in 1..<pattern.count where bytes[index + offset] != pattern[offset] {
                        match = false
                        break
                    }
                    if match { return true }
                }
            }
        }
        guard !regexes.isEmpty else { return false }
        let string = String(decoding: bytes, as: UTF8.self)
        let range = NSRange(string.startIndex..., in: string)
        return regexes.contains { $0.firstMatch(in: string, range: range) != nil }
    }
}
