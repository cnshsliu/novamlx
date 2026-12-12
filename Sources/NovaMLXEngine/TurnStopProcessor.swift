import Foundation
import MLX
import MLXLMCommon
import NovaMLXCore

/// LogitProcessor that detects turn separator patterns (e.g. `<|turn>`) in generated text
/// and forces EOS to prevent infinite generation loops on models that never emit EOS tokens.
///
/// Qwen3.6 uses `<|turn>user` / `<|turn>model` as turn separators but rarely emits
/// its configured EOS tokens (`<|im_end|>`), causing infinite generation loops.
/// This processor detects the separator string in decoded output and forces an EOS token.
///
/// Also detects bare multi-turn hallucination patterns (e.g. `user\n...\nassistant\n`)
/// when models generate conversation turns without emitting control tokens.
public final class TurnStopProcessor: LogitProcessor, @unchecked Sendable {

    private enum State {
        case active
        case stopDetected
        case done
    }

    private let stopPatterns: [String]
    private let eosTokenIds: Set<Int>
    private let decode: ([Int]) -> String
    private let hallucinationPatterns: [String]
    private let hallucinationThreshold: Int
    // Literal scan over the decoded window; see StopPatternScanner for why it is byte-level.
    private let stopScanner: StopPatternScanner
    private let hallucinationScanner: StopPatternScanner

    private var state: State = .active
    private var tokenBuffer: [Int] = []
    private var decodedText: String = ""
    private var decodedLength: Int = 0

    public init(
        stopPatterns: [String],
        eosTokenIds: Set<Int>,
        hallucinationPatterns: [String] = [],
        hallucinationThreshold: Int = 20,
        decode: @escaping @Sendable ([Int]) -> String
    ) {
        self.stopPatterns = stopPatterns
        self.eosTokenIds = eosTokenIds
        self.hallucinationPatterns = hallucinationPatterns
        self.hallucinationThreshold = hallucinationThreshold
        self.decode = decode
        self.stopScanner = StopPatternScanner(patterns: stopPatterns)
        self.hallucinationScanner = StopPatternScanner(patterns: hallucinationPatterns)
    }

    /// True once a stop pattern has been seen and the next sample must be EOS.
    var isConstraining: Bool {
        switch state {
        case .active:
            return false
        case .stopDetected, .done:
            return true
        }
    }

    public func prompt(_ prompt: MLXArray) {
        state = .active
        tokenBuffer = []
        decodedText = ""
        decodedLength = 0
    }

    public func process(logits: MLXArray) -> MLXArray {
        guard state == .stopDetected else { return logits }

        let vocabSize = logits.shape.last!
        var mask = [Bool](repeating: false, count: vocabSize)
        for id in eosTokenIds where id < vocabSize {
            mask[id] = true
        }
        let eosMask = MLXArray(mask)[.newAxis, 0...]

        state = .done
        let lastDim = logits.shape[logits.shape.count - 1]
        let maskSlice = eosMask[0..., 0..<lastDim]
        return MLX.where(maskSlice, logits, MLXArray(-Float.infinity))
    }

    public func didSample(token: MLXArray) {
        guard state == .active else { return }

        let tokenId = token.item(Int.self)
        tokenBuffer.append(tokenId)

        // Decoding the whole generation on every token is O(n) per token and
        // showed up as a growing gap under the GPU round time on long answers.
        // A short tail is enough: stop strings sit at the append boundary, and
        // the retained text is what the pattern scan sees.
        let lookback = min(8, tokenBuffer.count)
        let tail = Array(tokenBuffer.suffix(lookback))
        let tailNow = decode(tail)
        let tailBefore = lookback == 1 ? "" : decode(Array(tail.dropLast()))
        let common = tailNow.commonPrefix(with: tailBefore)
        let added = tailNow.dropFirst(common.count)
        guard !added.isEmpty else { return }

        decodedText.append(contentsOf: added)
        decodedLength = decodedText.count
        let scan = decodedText.count > 512 ? String(decodedText.suffix(512)) : decodedText

        if stopScanner.containsMatch(in: scan) {
            state = .stopDetected
            return
        }

        if tokenBuffer.count > hallucinationThreshold, !hallucinationPatterns.isEmpty,
           hallucinationScanner.containsMatch(in: scan)
        {
            state = .stopDetected
            return
        }
    }
}
