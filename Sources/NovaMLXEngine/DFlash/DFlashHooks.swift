import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

/// Calls installed on Qwen3.5 text and VLM backbones by `Scripts/install-dflash-hooks.swift`.
/// Upstream mlx-swift-lm has no `DFlashTarget`. The drafter still needs per-layer taps.
struct DFlashHooks {
    let embedding: Embedding
    let lmHead: (MLXArray) -> MLXArray
    let verify: (MLXArray, [KVCache]?, [Int]) -> (logits: MLXArray, fused: MLXArray)
    /// Qwen4: restore recurrent slots and `trim` attention caches instead of a
    /// state copy, so QSA index keys roll back with the keys (`QSAKVCache.trim`).
    var trimRollback = false
    /// Arm or clear verify recording (GDN / PLE inputs) for `prefixRollback`.
    var setRecording: ((Bool) -> Void)?
    /// Keep `keep` of `rows` verify rows in place, no replay. False when the
    /// model could not (no capture); the iterator then restores and replays.
    var prefixRollback: (([KVCache], Int, Int, [Int]) -> Bool)?

    static func make(model: any LanguageModel) -> DFlashHooks? {
        if let text = qwen4Text(model) {
            return DFlashHooks(
                embedding: text.dflashEmbedding,
                lmHead: { text.dflashLmHead($0) },
                verify: { tokens, cache, taps in
                    text.dflashVerify(tokens, cache: cache, tapLayerIds: taps)
                },
                trimRollback: true,
                setRecording: { text.dflashSetRecording($0) },
                prefixRollback: { cache, keep, rows, offsets in
                    text.dflashRollback(cache: cache, keep: keep, rows: rows, offsetsBefore: offsets)
                }
            )
        }
        if let text = model as? Qwen35Model {
            return DFlashHooks(
                embedding: text.novamlxDFlashEmbedding,
                lmHead: { text.novamlxDFlashLmHead($0) },
                verify: { tokens, cache, taps in
                    text.novamlxDFlashVerify(tokens, cache: cache, tapLayerIds: taps)
                }
            )
        }
        if let text = model as? Qwen35TextModel {
            return DFlashHooks(
                embedding: text.novamlxDFlashEmbedding,
                lmHead: { text.novamlxDFlashLmHead($0) },
                verify: { tokens, cache, taps in
                    text.novamlxDFlashVerify(tokens, cache: cache, tapLayerIds: taps)
                }
            )
        }
        if let vision = model as? MLXVLM.Qwen35 {
            return DFlashHooks(
                embedding: vision.novamlxDFlashEmbedding,
                lmHead: { vision.novamlxDFlashLmHead($0) },
                verify: { tokens, cache, taps in
                    vision.novamlxDFlashVerify(tokens, cache: cache, tapLayerIds: taps)
                }
            )
        }
        if let target = model as? any DFlashTarget {
            return DFlashHooks(
                embedding: target.dflashEmbedding,
                lmHead: { target.dflashLmHead($0) },
                verify: { tokens, cache, taps in
                    target.dflashVerify(tokens, cache: cache, tapLayerIds: taps)
                }
            )
        }
        return nil
    }

    /// Qwen4-35B-A3B / Flash-Next text backbone behind any of its wrappers.
    static func qwen4Text(_ model: any LanguageModel) -> Qwen4ExpTextModel? {
        if let text = model as? Qwen4ExpTextModel { return text }
        if let llm = model as? Qwen4ExpModel { return llm.dflashText }
        if let vlm = model as? MLXVLM.Qwen4Exp { return vlm.dflashText }
        return nil
    }
}
