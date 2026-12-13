import Foundation
import MLX
import MLXLMCommon
import MLXNN
import NovaMLXCore
import NovaMLXUtils

// MARK: - Compiled decode reporting

/// Models that publish how many single-token decode segments `mlx-swift-lm` compiled.
/// The conformance lives on the model types in MLXLMCommon; a second protocol here
/// would hide that one and make the cast in `MLXEngine` always fail.
public typealias CompiledDecodeReporting = MLXLMCommon.CompiledDecodeReporting

// MARK: - DFlash target

/// Same contract as `MLXLMCommon.DFlashTarget` — Qwen3/Qwen3.5/etc. conform there.
/// Keep a single protocol identity so `model.value as? any DFlashTarget` succeeds.
public typealias DFlashTarget = MLXLMCommon.DFlashTarget

public struct DFlashRoundStats: Sendable {
    public let proposed: Int
    public let accepted: Int
    public let cap: Int
    public let draftMs: Double
    public let verifyMs: Double
    public let acceptMs: Double
    public let rollbackMs: Double

    /// Tokens the drafter emitted before confidence scheduling. Equals `proposed`
    /// when the whole draft is verified.
    public let draftLen: Int
    /// Wall time of the whole round (draft start to round end); 0 when unset.
    public var roundMs: Double = 0
    /// Time from the previous round's end to this round's start: the caller
    /// consuming the tokens (detokenize, stream, IPC).
    public var gapMs: Double = 0
    /// Wall clock of the round's start (profiling: where a request's time goes).
    public var roundStart = Date()

    public init(
        proposed: Int, accepted: Int, cap: Int,
        draftMs: Double, verifyMs: Double, acceptMs: Double, rollbackMs: Double,
        draftLen: Int? = nil
    ) {
        self.proposed = proposed
        self.accepted = accepted
        self.cap = cap
        self.draftMs = draftMs
        self.verifyMs = verifyMs
        self.acceptMs = acceptMs
        self.rollbackMs = rollbackMs
        self.draftLen = draftLen ?? proposed
    }

    public var trace: String {
        "draft=\(draftLen) verified=\(proposed) accepted=\(accepted) cap=\(cap) "
            + "draftBuildMs=\(Self.ms(DFlashDraftModel._buildMs)) "
            + "draftMs=\(Self.ms(draftMs)) verifyMs=\(Self.ms(verifyMs)) "
            + "acceptMs=\(Self.ms(acceptMs)) rollbackMs=\(Self.ms(rollbackMs)) roundMs=\(Self.ms(roundMs)) gapMs=\(Self.ms(gapMs))"
    }

    private static func ms(_ value: Double) -> String {
        String(format: "%.1f", value)
    }
}

public enum DFlashError: Error, Sendable {
    case invalidConfig(String)
}

/// Greedy accept: matching draft prefix, then the first target token that disagrees.
public enum DFlashAccept {
    public struct Result: Sendable, Equatable {
        public let accepted: Int
        public let committed: [Int]
    }

    public static func greedy(drafted: [Int], targetArgmax: [Int]) -> Result {
        var accepted = 0
        while accepted < drafted.count, accepted < targetArgmax.count,
              drafted[accepted] == targetArgmax[accepted]
        {
            accepted += 1
        }
        var committed = Array(drafted.prefix(accepted))
        if accepted < targetArgmax.count {
            committed.append(targetArgmax[accepted])
        }
        return Result(accepted: accepted, committed: committed)
    }
}

/// Bounds for DFlash verify capture and chunked prefill.
public enum DFlashLimits {
    public static let prefillChunkTokens = 4096

    /// GDN spec-capture is only valid for the short verify window.
    public static func shouldRecordSpec(sequenceLength: Int) -> Bool {
        (2...8192).contains(sequenceLength)
    }
}

public struct DFlashConfig: Sendable {
    public var hiddenSize: Int
    public var vocabSize: Int
    public var numHiddenLayers: Int
    public var numKeyValueHeads: Int
    public var blockSize: Int
    public var convKernelSize: Int
    public var maskTokenId: Int
    public var selectorRank: Int
    public var selectorTopK: Int
    public var targetLayerIds: [Int]
    /// Group width of the local conv. Checkpoints that omit it use 16.
    public var convGroupSize: Int = 16
    public var numAttentionHeads: Int = 1
    public var headDim: Int = 0
    public var intermediateSize: Int = 0
    public var rmsNormEps: Float = 1e-6
    public var ropeTheta: Float = 1_000_000
    public var maxPositionEmbeddings: Int = 262_144
    public var layerTypes: [String] = []
    public var slidingWindow: Int?
    public var isDFlash2: Bool

    public static func fromJSON(_ data: Data) throws -> DFlashConfig {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw DFlashError.invalidConfig("not a JSON object")
        }
        let nested = json["dflash_config"] as? [String: Any] ?? [:]
        func value(_ key: String) -> Any? {
            json[key] ?? nested[key]
        }
        let architectures = json["architectures"] as? [String] ?? []
        let isDFlash2Arch = architectures.contains { $0.localizedCaseInsensitiveContains("dflash2") }
        let selectorRank = jsonInt(value("selector_rank"))
        let selectorTopK = jsonInt(value("selector_top_k"))
        if isDFlash2Arch && (selectorRank == nil || selectorTopK == nil) {
            throw DFlashError.invalidConfig("DFlash2 config is missing selector_rank or selector_top_k")
        }
        let rank = selectorRank ?? 0
        let topK = selectorTopK ?? 0
        var cfg = DFlashConfig(
            hiddenSize: jsonInt(value("hidden_size")) ?? 0,
            vocabSize: jsonInt(value("vocab_size")) ?? 0,
            numHiddenLayers: jsonInt(value("num_hidden_layers")) ?? 1,
            numKeyValueHeads: jsonInt(value("num_key_value_heads")) ?? 1,
            // A causal drafter's later rows cannot change earlier proposals, so a
            // block wider than the trained one is safe (the target rejects what
            // it disagrees with). `NOVAMLX_DFLASH_BLOCK` widens it.
            blockSize: Int(ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_BLOCK"] ?? "")
                ?? jsonInt(value("block_size")) ?? 8,
            convKernelSize: jsonInt(value("conv_kernel_size")) ?? 0,
            maskTokenId: jsonInt(value("mask_token_id")) ?? 0,
            selectorRank: rank,
            selectorTopK: topK,
            targetLayerIds: jsonInts(value("target_layer_ids")),
            isDFlash2: isDFlash2Arch || (rank > 0 && topK > 0)
        )
        cfg.convGroupSize = jsonInt(value("conv_group_size")) ?? 16
        let hidden = cfg.hiddenSize
        let heads = jsonInt(value("num_attention_heads")) ?? max(cfg.numKeyValueHeads, 1)
        cfg.numAttentionHeads = max(heads, 1)
        cfg.headDim = jsonInt(value("head_dim"))
            ?? (hidden > 0 ? max(hidden / cfg.numAttentionHeads, 1) : 1)
        cfg.intermediateSize = jsonInt(value("intermediate_size")) ?? max(hidden, 1)
        cfg.rmsNormEps = jsonFloat(value("rms_norm_eps")) ?? 1e-6
        let rope = json["rope_parameters"] as? [String: Any] ?? [:]
        cfg.ropeTheta = jsonFloat(value("rope_theta")) ?? jsonFloat(rope["rope_theta"]) ?? 1_000_000
        cfg.maxPositionEmbeddings = jsonInt(value("max_position_embeddings")) ?? 262_144
        cfg.layerTypes = json["layer_types"] as? [String] ?? []
        cfg.slidingWindow = jsonInt(value("sliding_window"))
        return cfg
    }
}

/// The pool model is a DFlash draft, or the directory is a DFlash checkpoint
/// loaded as some other class. Weights are read once from disk.
/// Returns the drafter even when the selector is missing, so the caller can
/// fall back to plain decode instead of another speculative iterator.
func dflashDrafterReady(_ model: Any, draftModelId: String) -> DFlashDraftModel? {
    let dir = NovaMLXPaths.directory(forModelId: draftModelId)
    if let drafter = model as? DFlashDraftModel {
        if !drafter.hasSpeculativeWeights {
            drafter.loadSpeculativeWeightsIfPresent(at: dir)
        }
        return drafter
    }
    guard NovaMLXEngine.isDFlashDraftConfig(at: dir) else { return nil }
    return DFlashDiskDrafters.shared.drafter(at: dir)
}

/// Disk-built DFlash drafts for checkpoints the model pool did not instantiate
/// as ``DFlashDraftModel``. One instance per directory.
private final class DFlashDiskDrafters: @unchecked Sendable {
    static let shared = DFlashDiskDrafters()
    private let lock = NovaMLXLock()
    private var models: [String: DFlashDraftModel] = [:]

    func drafter(at dir: URL) -> DFlashDraftModel {
        let key = dir.path
        if let cached = lock.withLock({ models[key] }) { return cached }
        let model: DFlashDraftModel
        if let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
           let config = try? DFlashConfig.fromJSON(data)
        {
            let built = DFlashDraftModel(config)
            built.loadSpeculativeWeightsIfPresent(at: dir)
            model = built
        } else {
            model = DFlashDraftModel(DFlashConfig(
                hiddenSize: 1, vocabSize: 1, numHiddenLayers: 1, numKeyValueHeads: 1,
                blockSize: 8, convKernelSize: 0, maskTokenId: 0,
                selectorRank: 0, selectorTopK: 0, targetLayerIds: [],
                isDFlash2: false
            ))
        }
        lock.withLock { models[key] = model }
        return model
    }
}

/// True when a DFlash checkpoint is on disk with weights the drafter can read.
/// Config alone is not enough: a failed download must not look companionReady.
public func dflashCompanionReady(modelId: String) -> Bool {
    let dir = NovaMLXPaths.directory(forModelId: modelId)
    guard NovaMLXEngine.isDFlashDraftConfig(at: dir) else { return false }
    guard let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
          (try? DFlashConfig.fromJSON(data)) != nil
    else { return false }
    if let files = try? FileManager.default.contentsOfDirectory(atPath: dir.path),
       files.contains(where: { $0.hasSuffix(".safetensors") })
    {
        return true
    }
    return FileManager.default.fileExists(
        atPath: dir.appendingPathComponent("model.safetensors.index.json").path)
}

func adaptiveVerifyConfig(for request: InferenceRequest) -> AdaptiveVerifyConfig {
    var config = AdaptiveVerifyConfig.resolved(
        modeOverride: request.adaptiveVerify,
        minOverride: request.adaptiveVerifyMin,
        maxOverride: request.adaptiveVerifyMax
    )
    let env = ProcessInfo.processInfo.environment
    if env["NOVAMLX_ADAPTIVE_VERIFY_FIXED_COST"] == nil,
       env["NOVAMLX_ADAPTIVE_VERIFY_MARGINAL_COST"] == nil,
       let profile = DFlashVerifyCost.profile(forTarget: request.model)
    {
        config.fixedCost = profile.fixed
        config.marginalCost = profile.marginal
        config.slowMarginalCost = profile.marginal
    }
    return config
}

/// Measured verify cost per target, in units of one decode step. Qwen4-35B-A3B
/// (M4 Max, 4-bit, compiled verify kernels): 2 rows 19 ms, 4 rows 23 ms, 7 rows
/// 26 ms against a 15 ms step, so rows are cheap and long blocks pay off.
/// With the default profile (2.0 + 0.40/row) it verified ~4 rows (117 tok/s);
/// with this one it verifies more (125 tok/s on the same prompt).
enum DFlashVerifyCost {
    static func profile(forTarget id: String) -> (fixed: Double, marginal: Double)? {
        let leaf = (id.split(separator: "/").last.map(String.init) ?? id).lowercased()
        if leaf.contains("qwen4-35b-a3b") || leaf.contains("qwen4_35b_a3b") {
            return (1.0, 0.12)
        }
        return nil
    }
}

/// Running accept/reject totals for one generation. The HTTP response reads
/// these after the iterator finishes.
final class SpeculationMeter: @unchecked Sendable {
    private let lock = NSLock()
    private var proposed = 0
    private var accepted = 0

    func record(proposed: Int, accepted: Int) {
        lock.lock()
        self.proposed += max(proposed, 0)
        self.accepted += max(accepted, 0)
        lock.unlock()
    }

    var totals: (proposed: Int, accepted: Int) {
        lock.lock()
        defer { lock.unlock() }
        return (proposed, accepted)
    }
}

func adaptivePositionTemperatures(
    config: AdaptiveVerifyConfig,
    calibrator: AdaptiveVerifyCalibrator?,
    key: String?
) -> [Float]? {
    guard config.mode == .adaptive, let calibrator, let key else { return nil }
    let temperatures = calibrator.temperatures(for: key)
    return temperatures.isEmpty ? nil : temperatures
}

func recordAdaptiveVerifyOutcome(
    calibrator: AdaptiveVerifyCalibrator?,
    key: String?,
    rawConfidences: [Float],
    verified: Int,
    accepted: Int,
    prior: Float
) {
    guard let calibrator, let key, verified > 0 else { return }
    let slice = Array(rawConfidences.prefix(verified))
    guard !slice.isEmpty else { return }
    calibrator.observe(
        confidences: slice,
        accepted: min(max(accepted, 0), slice.count),
        key: key,
        prior: prior
    )
}

/// Fit rounds a previous request left in memory, before this request reads temperatures.
func beginAdaptiveVerifyRequest(key: String) {
    AdaptiveVerifyCalibrator.shared.flush(pairKey: key)
}

/// Fit this request's rounds after decode timing has already been captured.
func finishAdaptiveVerifyRequest(key: String?) {
    guard let key else { return }
    AdaptiveVerifyCalibrator.shared.flush(pairKey: key)
}

/// Start a DFlash2 iterator when the checkpoint is a real drafter and the
/// request is greedy. Temperature above 0 stays on the ordinary sampler:
/// block accept is argmax. Returns nil when this request should not speculate.
func openDFlashIterator(
    model: any LanguageModel,
    draftModelId: String,
    input: LMInput,
    cache: [KVCache]?,
    parameters: GenerateParameters,
    processor: LogitProcessor?,
    promptTokenCount: Int,
    logTag: String,
    verifyConfig: AdaptiveVerifyConfig = .resolved(),
    calibrationKey: String? = nil,
    calibrator: AdaptiveVerifyCalibrator? = nil
) throws -> DFlashTokenIterator? {
    let tOpen = Date()
    GPUHeartbeat.shared.setModel(model)
    let drafter = dflashDrafterReady(model, draftModelId: draftModelId)
    let canTap = model is any DFlashTarget || DFlashHooks.make(model: model) != nil
    let readyMs = Date().timeIntervalSince(tOpen) * 1000
    let promptOK = promptTokenCount <= ResourceLimits.dflashMaxPromptTokens
    let greedy = parameters.temperature <= 0
    guard greedy, promptOK, canTap, let drafter, drafter.hasSpeculativeWeights else {
        if !greedy {
            NovaMLXLog.info(
                "[\(logTag)] DFlash2 '\(draftModelId)' idle — temperature \(parameters.temperature) > 0; one-token decode"
            )
        } else if drafter?.hasSpeculativeWeights != true {
            NovaMLXLog.info(
                "[\(logTag)] DFlash2 '\(draftModelId)' has no path-selector weights — plain decode"
            )
        } else if !canTap {
            NovaMLXLog.info(
                "[\(logTag)] DFlash2 '\(draftModelId)' target has no hidden-state taps — plain decode"
            )
        } else {
            NovaMLXLog.info(
                "[\(logTag)] Skipping DFlash2 — prompt \(promptTokenCount) > \(ResourceLimits.dflashMaxPromptTokens) tok"
            )
        }
        return nil
    }
    let iterator = try DFlashTokenIterator(
        input: input,
        model: model,
        drafter: drafter,
        mainCache: cache,
        parameters: parameters,
        processor: processor,
        verifyConfig: verifyConfig,
        calibrationKey: calibrationKey,
        calibrator: calibrator
    )
    let kind = drafter.hasBlockWeights ? "block" : "selector"
    NovaMLXLog.info(String(
        format: "[\(logTag)] DFlash2 open: drafter %.1f ms, prefill %.1f ms (%d tok) processor=%@",
        readyMs, iterator.promptPrefillTime * 1000, promptTokenCount,
        processor.map { String(describing: type(of: $0)) } ?? "none"))
    let activeCalibrator = calibrationKey == nil ? nil : (calibrator ?? .shared)
    let calibrationNote = activeCalibrator.map { " " + $0.summary(for: calibrationKey ?? "") } ?? ""
    NovaMLXLog.info(
        "[\(logTag)] DFlash2 draft=\(draftModelId) block=\(drafter.config.blockSize) weights=\(kind) verify=\(verifyConfig.summary)\(calibrationNote)"
    )
    return iterator
}

/// DFlash2 iterator. Refuses to start unless the path selector and local conv
/// are installed, so a weightless stub cannot log a boost and then run plain decode.
/// Apple GPUs drop their clock after a short idle, and the next burst runs
/// slowly until it recovers (a 57-token Qwen4 prefill: about 90 ms warm, 280 ms
/// after 1.5 s idle). Before a request's prefill, after an idle gap, spin a
/// trivial kernel for `NOVAMLX_GPU_WARMUP_MS` (default 25) so the clock is up
/// when the real work arrives (oMLX `_GpuKeepalive` does the same during
/// expert reads). `NOVAMLX_GPU_WARMUP_MS=0` disables it.
enum GPUClockWarmup {
    nonisolated(unsafe) static var lastUse = Date.distantPast
    static let budgetMs: Double =
        Double(ProcessInfo.processInfo.environment["NOVAMLX_GPU_WARMUP_MS"] ?? "") ?? 25
    static let idleThreshold: TimeInterval = 0.3

    static func warmIfIdle() {
        defer { lastUse = Date() }
        guard budgetMs > 0, Date().timeIntervalSince(lastUse) > idleThreshold else { return }
        let x = MLXArray.zeros([1 << 20], dtype: .float32)
        let start = Date()
        while Date().timeIntervalSince(start) * 1000 < budgetMs {
            eval(x + 1)
        }
    }
}

public struct DFlashTokenIterator: TokenIteratorProtocol {
    let target: (any DFlashTarget)?
    let hooks: DFlashHooks?
    let drafter: DFlashDraftModel
    var mainCache: [KVCache]
    var processor: LogitProcessor?
    public var tokenCount = 0
    public let maxTokens: Int?
    public var promptPrefillTime: TimeInterval = 0.0
    public var totalProposed = 0
    public var totalAccepted = 0
    public var onSpeculationRound: (@Sendable (DFlashRoundStats) -> Void)?
    /// Synchronous diagnostic only: output offset, committed IDs, target logits
    /// [1, verify width, vocabulary], and live cache before rollback. Never
    /// substitute replay logits: those did not decide the emitted tokens.
    var inspectVerify: ((Int, [Int], MLXArray, [KVCache]) -> Void)?
    public var state: LMOutput.State? { nil }

    private var pendingTokens = [Int]()
    private var pendingIndex = 0
    private var pending: Int = 0
    private var lastLogits: MLXArray
    private var lastHidden: MLXArray
    private var capPolicy: DFlashCapPolicy
    private let verifyConfig: AdaptiveVerifyConfig
    private let calibrationKey: String?
    private let calibrator: AdaptiveVerifyCalibrator?
    private var draftCache: [DFlashCtxCache]
    private var cacheBackup: [KVCache]
    /// Trim-rollback hooks (Qwen4): recurrent slot state before the verify.
    private var recurrentBackup: [Int: ([MLXArray], Int)] = [:]
    private var offsetsBefore: [Int] = []
    private var rollbackWidth = 0
    private let tap: [Int]
    /// Start of the current speculative round (wall-clock trace only).
    private var roundStart = Date()
    private var lastRoundEnd: Date?
    /// Drafter context takes every committed row (prompt and accepted drafts),
    /// as oMLX feeds it. Enabled for the trim-rollback (Qwen4) hooks.
    private var fullContext: Bool { hooks?.trimRollback == true }

    /// The next block, queued behind the verify on the assumption that every
    /// draft is accepted (`rows` verify rows entered the drafter context).
    struct Predraft {
        let tokens: MLXArray
        let confidences: MLXArray
        let cache: [(MLXArray?, MLXArray?, Int)]
        let rows: Int
    }
    /// Prompt-lookup drafts (oMLX `context_copy`): copied runs beat the learned
    /// drafter on repeated text (code being edited, quoted files).
    private var lookup = PromptLookupDraft()
    nonisolated(unsafe) static var lookupEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_LOOKUP"] != "0"
    private var pendingPredraft: Predraft?
    /// Set by `finishRound` when the round accepted every draft.
    private var predraftUsable = false
    /// `NOVAMLX_DFLASH_PREDRAFT=1` queues the next block behind the verify.
    /// Off by default: the GPU runs it after the verify anyway (serial queue),
    /// and rejected rounds waste it. Measured 209 -> 199 tok/s with it on.
    nonisolated(unsafe) static var predraftEnabled =
        ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PREDRAFT"] == "1"

    /// State of every recurrent slot. MLX arrays are immutable, so holding the
    /// references is the copy (same as `Qwen4MtpTokenIterator`).
    /// `NOVAMLX_DFLASH_REPLAY_ROLLBACK=1` (or tests) forces restore-and-replay
    /// instead of the in-place prefix rollback.
    nonisolated(unsafe) static var forceReplayRollback =
        ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_REPLAY_ROLLBACK"] == "1"
    static func recurrentSnapshot(_ cache: [KVCache]) -> [Int: ([MLXArray], Int)] {
        var saved: [Int: ([MLXArray], Int)] = [:]
        for (i, c) in cache.enumerated() where c is ArraysCache {
            saved[i] = (c.state, c.offset)
        }
        return saved
    }

    public init(
        input: LMInput,
        target: any DFlashTarget,
        drafter: DFlashDraftModel,
        mainCache: [KVCache]? = nil,
        parameters: GenerateParameters,
        processor: LogitProcessor? = nil,
        verifyConfig: AdaptiveVerifyConfig = .resolved(),
        calibrationKey: String? = nil,
        calibrator: AdaptiveVerifyCalibrator? = nil
    ) throws {
        try self.init(
            input: input,
            target: target,
            hooks: nil,
            drafter: drafter,
            mainCache: mainCache,
            parameters: parameters,
            processor: processor,
            cacheModel: target,
            verifyConfig: verifyConfig,
            calibrationKey: calibrationKey,
            calibrator: calibrator
        )
    }

    /// Same loop as the `DFlashTarget` init. Uses installed `novamlxDFlash*` taps when
    /// the backbone (upstream Qwen3.5, or the VLM) does not conform to `DFlashTarget`.
    public init(
        input: LMInput,
        model: any LanguageModel,
        drafter: DFlashDraftModel,
        mainCache: [KVCache]? = nil,
        parameters: GenerateParameters,
        processor: LogitProcessor? = nil,
        verifyConfig: AdaptiveVerifyConfig = .resolved(),
        calibrationKey: String? = nil,
        calibrator: AdaptiveVerifyCalibrator? = nil
    ) throws {
        if let target = model as? any DFlashTarget {
            try self.init(
                input: input, target: target, drafter: drafter, mainCache: mainCache,
                parameters: parameters, processor: processor, verifyConfig: verifyConfig,
                calibrationKey: calibrationKey, calibrator: calibrator)
            return
        }
        guard let hooks = DFlashHooks.make(model: model) else {
            throw DFlashError.invalidConfig("target has no DFlash hidden-state taps")
        }
        try self.init(
            input: input,
            target: nil,
            hooks: hooks,
            drafter: drafter,
            mainCache: mainCache,
            parameters: parameters,
            processor: processor,
            cacheModel: model,
            verifyConfig: verifyConfig,
            calibrationKey: calibrationKey,
            calibrator: calibrator
        )
    }

    /// Both public inits delegate here. A delegating init cannot assign `let`
    /// properties on another path, which is what the Apple Silicon compiler rejected.
    private init(
        input: LMInput,
        target: (any DFlashTarget)?,
        hooks: DFlashHooks?,
        drafter: DFlashDraftModel,
        mainCache: [KVCache]?,
        parameters: GenerateParameters,
        processor: LogitProcessor?,
        cacheModel: any LanguageModel,
        verifyConfig: AdaptiveVerifyConfig,
        calibrationKey: String?,
        calibrator: AdaptiveVerifyCalibrator?
    ) throws {
        guard drafter.hasSpeculativeWeights else {
            throw DFlashError.invalidConfig(
                "DFlash2 path selector and local conv are not loaded; refusing to claim a boost for plain decode"
            )
        }
        if drafter.hasBlockWeights {
            if let target {
                drafter.bind(
                    embed: target.dflashEmbedding,
                    lmHead: { target.dflashLmHead($0) }
                )
            } else if let hooks {
                drafter.bind(embed: hooks.embedding, lmHead: hooks.lmHead)
            }
        }
        self.target = target
        self.hooks = hooks
        self.drafter = drafter
        self.mainCache = try mainCache ?? cacheModel.newCache(parameters: parameters)
        self.processor = processor ?? parameters.processor()
        self.maxTokens = parameters.maxTokens
        self.tap = drafter.config.targetLayerIds.isEmpty ? [0] : drafter.config.targetLayerIds
        let maxCap = Swift.max(1, drafter.config.blockSize - 1)
        // Qwen4 (trim-rollback hooks): a 2-row verify costs about one decode
        // step (13 vs 12 ms) and always commits at least one token, so parking
        // the drafter for dense steps only loses throughput.
        self.capPolicy = hooks?.trimRollback == true
            ? DFlashCapPolicy(maxCap: maxCap, parkBelow: 0)
            : DFlashCapPolicy(maxCap: maxCap)
        self.verifyConfig = verifyConfig
        self.calibrationKey = calibrationKey
        self.calibrator = calibrationKey == nil ? nil : (calibrator ?? .shared)
        self.draftCache = []
        self.cacheBackup = []
        self.lastLogits = MLXArray.zeros([1, 1])
        self.lastHidden = MLXArray.zeros([1, 1, 1])
        let start = Date()
        try prepare(input: input)
        self.promptPrefillTime = Date().timeIntervalSince(start)
    }

    private func verify(_ tokens: MLXArray) -> (logits: MLXArray, fused: MLXArray) {
        if let target {
            return target.dflashVerify(tokens, cache: mainCache, tapLayerIds: tap)
        }
        return hooks!.verify(tokens, mainCache, tap)
    }

    mutating func prepare(input: LMInput) throws {
        GPUClockWarmup.warmIfIdle()
        processor?.prompt(input.text.tokens)
        var prompt = input.text.tokens
        if prompt.ndim == 1 { prompt = prompt.reshaped(1, -1) }
        let total = prompt.dim(1)
        guard total > 0 else { return }
        let chunk = DFlashLimits.prefillChunkTokens
        var logits = MLXArray.zeros([1, 1, 1])
        var fused = MLXArray.zeros([1, 1, 1])
        var start = 0
        if fullContext, draftCache.isEmpty, drafter.hasBlockWeights {
            draftCache = drafter.makeCache()
        }
        while start < total {
            let end = Swift.min(start + chunk, total)
            let slice = prompt[0..., start ..< end]
            let step = verify(slice)
            logits = step.logits[0..., (-1)..., 0...]
            if fullContext, drafter.hasBlockWeights, end < total {
                // Earlier chunks go straight into the drafter context; the
                // last chunk is held back and fed with the first draft.
                drafter.appendContext(step.fused, cache: draftCache)
                eval(logits, draftCache.compactMap(\.keys))
            } else {
                eval(logits, step.fused)
            }
            fused = step.fused
            start = end
        }
        lastLogits = logits
        lastHidden = fullContext ? fused : fused[0..., (-1)..., 0...]
        var stepLogits = logits[0..., -1, 0...]
        stepLogits = processor?.process(logits: stepLogits) ?? stepLogits
        let token = argMax(stepLogits, axis: -1).item(Int.self)
        processor?.didSample(token: MLXArray([Int32(token)]))
        pending = token
        pendingTokens = [token]
        if Self.lookupEnabled, fullContext {
            lookup.reset(prompt: input.text.tokens.asArray(Int32.self).map(Int.init) + [token])
        }
    }

    mutating func speculateRound() {
        roundStart = Date()
        let budget = maxTokens.map { $0 - tokenCount } ?? (capPolicy.maxCap + 1)
        guard budget > 0 else { return }
        let probed = capPolicy.cap == 0 && capPolicy.shouldProbe
        let policyCap = Swift.min(probed ? capPolicy.maxCap : capPolicy.cap, budget - 1)
        if policyCap <= 0 {
            denseStep()
            capPolicy.observe(accepted: 0, capUsed: 0)
            return
        }
        // Fixed mode keeps the acceptance-rate cap. Adaptive drafts the full
        // block (while the policy is not parked) and then keeps a confidence
        // prefix. Parking still skips the draft entirely.
        let draftBudget = verifyConfig.mode == .adaptive
            ? Swift.min(capPolicy.maxCap, budget - 1)
            : policyCap

        let tDraft = Date()
        let anchor = MLXArray([Int32(pending)]).reshaped(1, 1)
        let fullIDs: [Int]
        let confidences: [Float]
        let copied = Self.lookupEnabled && fullContext
            ? lookup.propose(limit: Swift.min(draftBudget, PromptLookupDraft.maxCopy)) : []
        if !copied.isEmpty {
            // A copy is a verbatim repeat of an earlier run, so it gets full
            // confidence and is verified whole.
            pendingPredraft = nil
            predraftUsable = false
            fullIDs = copied
            confidences = [Float](repeating: 1, count: copied.count)
        } else if let p = pendingPredraft, predraftUsable {
            // Last round accepted in full: the block is already drafted.
            pendingPredraft = nil
            predraftUsable = false
            let ids = p.tokens.asArray(Int32.self).map(Int.init)
            var conf = p.confidences.asArray(Float.self)
            let n = Swift.min(ids.count, draftBudget)
            if conf.count < ids.count { conf += [Float](repeating: 0, count: ids.count - conf.count) }
            fullIDs = Array(ids.prefix(n))
            confidences = Array(conf.prefix(n))
        } else if drafter.hasBlockWeights {
            if let p = pendingPredraft {
                // Not all drafts accepted: drop the queued block and rewind
                // the drafter context it appended.
                for (slot, s) in zip(draftCache, p.cache) { slot.restore(s) }
                pendingPredraft = nil
            }
            predraftUsable = false
            if draftCache.isEmpty { draftCache = drafter.makeCache() }
            let proposal = drafter.draftBlock(
                anchorId: pending, targetHidden: lastHidden, cache: draftCache,
                cap: draftBudget, marginScale: verifyConfig.marginScale,
                fullContext: fullContext)
            fullIDs = proposal.tokens
            confidences = proposal.confidences
        } else {
            let proposal = drafter.proposeGreedy(
                anchorLogits: lastLogits, hidden: lastHidden, cap: draftBudget,
                marginScale: verifyConfig.marginScale)
            fullIDs = proposal.ids
            confidences = proposal.confidences
        }
        let draftMs = Date().timeIntervalSince(tDraft) * 1000
        if fullIDs.isEmpty {
            denseStep()
            capPolicy.observe(accepted: 0, capUsed: 0)
            return
        }
        let verifyLen = verifyConfig.verifyLength(
            confidences: confidences, draftCount: fullIDs.count, fixedLength: policyCap,
            positionTemperatures: adaptivePositionTemperatures(
                config: verifyConfig, calibrator: calibrator, key: calibrationKey))
        let drafted = Array(fullIDs.prefix(verifyLen))
        if drafted.isEmpty {
            denseStep()
            capPolicy.observe(accepted: 0, capUsed: 0)
            return
        }
        let verifyIds = concatenated(
            [anchor, MLXArray(drafted.map { Int32($0) }).reshaped(1, -1)], axis: 1)
        if let hooks {
            if hooks.trimRollback {
                recurrentBackup = Self.recurrentSnapshot(mainCache)
                offsetsBefore = mainCache.map(\.offset)
                rollbackWidth = drafted.count + 1
                hooks.setRecording?(true)
            } else {
                cacheBackup = mainCache.map { $0.copy() }
            }
        }
        let tVerify = Date()
        let verified = verify(verifyIds)
        // Greedy accept needs only the row argmaxes: evaluate them with the
        // verify (one GPU round trip) instead of after it. Turn-stop and
        // thinking-budget processors leave logits untouched until they trip
        // (`processorAllowsPacket`), so they take the batched path too.
        let batchedArgmax = processor == nil
            || FlintChatDecode.processorAllowsPacket(processor)
        let rowArgmax = batchedArgmax ? argMax(verified.logits[0], axis: -1) : nil
        // Predraft (oMLX): queue the next block now, assuming every draft is
        // accepted, so the GPU drafts right behind the verify. Kept only when
        // the round accepts in full; otherwise the drafter cache is restored.
        var predraft: Predraft?
        if let rowArgmax, Self.predraftEnabled, fullContext, drafter.hasBlockWeights,
           !draftCache.isEmpty, verified.fused.ndim >= 2
        {
            let saved = draftCache.map { $0.snapshot() }
            let nextBudget = Swift.min(capPolicy.maxCap, (maxTokens.map { $0 - tokenCount } ?? 64) - drafted.count - 2)
            if nextBudget > 0 {
                let lazy = drafter.draftBlockLazy(
                    anchor: rowArgmax[(-1)...], targetHidden: verified.fused, cache: draftCache,
                    cap: nextBudget, marginScale: verifyConfig.marginScale)
                predraft = Predraft(tokens: lazy.tokens, confidences: lazy.confidences,
                                    cache: saved, rows: drafted.count + 1)
            } else {
                for (slot, s) in zip(draftCache, saved) { slot.restore(s) }
            }
        }
        if let rowArgmax {
            eval(rowArgmax, verified.fused)
            if let p = predraft { asyncEval(p.tokens, p.confidences) }
        } else {
            eval(verified.logits, verified.fused)
        }
        let verifyMs = Date().timeIntervalSince(tVerify) * 1000
        pendingPredraft = predraft
        finishRound(
            drafted: drafted, step: verified, draftMs: draftMs, verifyMs: verifyMs,
            draftLen: fullIDs.count, rawConfidences: confidences,
            precomputedArgmax: rowArgmax.map { $0.asArray(Int32.self).map(Int.init) })
    }

    /// Accept a verified block. The `DFlashTarget` path uses `dflashRollback`.
    /// Hook taps have no rollback, so a partial accept restores the pre-verify
    /// snapshot and replays only the kept prefix. The bonus token stays out of
    /// the cache. A length mismatch restores and takes one target token.
    private mutating func finishRound(
        drafted: [Int],
        step: (logits: MLXArray, fused: MLXArray),
        draftMs: Double,
        verifyMs: Double,
        draftLen: Int,
        rawConfidences: [Float],
        precomputedArgmax: [Int]? = nil
    ) {
        let tAccept = Date()
        let argmax = precomputedArgmax ?? argmaxRows(step.logits)
        let result = DFlashAccept.greedy(drafted: drafted, targetArgmax: argmax)
        let acceptMs = Date().timeIntervalSince(tAccept) * 1000
        let decision = DFlashBlockCheck.decide(
            draftCount: drafted.count,
            logitLength: argmax.count,
            fusedLength: step.fused.ndim >= 2 ? step.fused.dim(1) : 0,
            accepted: result.accepted
        )
        if decision.acceptNormally {
            inspectVerify?(tokenCount, result.committed, step.logits, mainCache)
        }
        let tRoll = Date()
        defer { hooks?.setRecording?(false) }
        if decision.acceptNormally, hooks != nil, decision.nRejected > 0,
           !Self.forceReplayRollback,
           let prefix = hooks?.prefixRollback,
           prefix(mainCache, result.accepted + 1, rollbackWidth, offsetsBefore)
        {
            // Kept rows rebuilt in place from the verify capture: no replay.
            recurrentBackup = [:]
            rememberBonus(from: step, accepted: result.accepted)
        } else if decision.acceptNormally, hooks != nil, decision.nRejected > 0 {
            // The verify already wrote rejected drafts into the cache. Restore
            // the snapshot and replay only the kept prefix so the bonus stays out.
            restoreMainCache()
            let kept = [pending] + Array(drafted.prefix(result.accepted))
            let replayed = replay(kept)
            rememberBonus(from: replayed, accepted: result.accepted)
        } else if decision.acceptNormally {
            if let target, decision.nRejected > 0 {
                target.dflashRollback(
                    cache: mainCache, nRejected: decision.nRejected, specWidth: decision.specWidth)
            }
            rememberBonus(from: step, accepted: result.accepted)
            if decision.nRejected == 0, let p = pendingPredraft, p.rows == drafted.count + 1,
               result.committed.count == drafted.count + 1
            {
                // Full accept: the queued block was drafted from exactly the
                // context and anchor (the bonus) this round committed.
                predraftUsable = true
            }
        } else if hooks != nil {
            restoreMainCache()
        } else if let target {
            target.dflashRollback(
                cache: mainCache, nRejected: decision.nRejected, specWidth: decision.specWidth)
            let anchorLeft = decision.specWidth - decision.nRejected
            if anchorLeft > 0 {
                target.dflashRollback(cache: mainCache, nRejected: anchorLeft, specWidth: anchorLeft)
            }
        }
        let rollbackMs = Date().timeIntervalSince(tRoll) * 1000
        let acceptedCount = decision.acceptNormally ? result.accepted : 0
        if decision.acceptNormally {
            recordAdaptiveVerifyOutcome(
                calibrator: calibrator, key: calibrationKey,
                rawConfidences: rawConfidences, verified: drafted.count,
                accepted: acceptedCount, prior: verifyConfig.confidenceTemperature)
        }
        capPolicy.observe(
            accepted: acceptedCount, capUsed: drafted.count,
            scaleToMaxCap: verifyConfig.mode == .adaptive)
        totalProposed += drafted.count
        if decision.acceptNormally, !result.committed.isEmpty {
            totalAccepted += result.accepted
            if Self.lookupEnabled, fullContext {
                // Index what this round committed and score the copy for the next.
                lookup.extend(committed: result.committed)
                lookup.observe(accepted: result.accepted, drafted: drafted.count)
            }
            pendingTokens.append(contentsOf: result.committed)
            if let last = result.committed.last {
                pending = last
                for tid in result.committed {
                    processor?.didSample(token: MLXArray([Int32(tid)]))
                }
            }
            var stats = DFlashRoundStats(
                proposed: drafted.count, accepted: result.accepted, cap: drafted.count,
                draftMs: draftMs, verifyMs: verifyMs,
                acceptMs: acceptMs, rollbackMs: rollbackMs,
                draftLen: draftLen
            )
            let end = Date()
            stats.roundMs = end.timeIntervalSince(roundStart) * 1000
            stats.roundStart = roundStart
            stats.gapMs = lastRoundEnd.map { roundStart.timeIntervalSince($0) * 1000 } ?? 0
            lastRoundEnd = end
            onSpeculationRound?(stats)
            return
        }
        if !decision.acceptNormally {
            NovaMLXLog.info("[DFlash] Block length mismatch — dropped the draft and took one target token")
            onSpeculationRound?(
                DFlashRoundStats(
                    proposed: drafted.count, accepted: 0, cap: drafted.count,
                    draftMs: draftMs, verifyMs: verifyMs,
                    acceptMs: acceptMs, rollbackMs: rollbackMs,
                    draftLen: draftLen
                )
            )
        }
        denseStep()
    }

    private mutating func rememberBonus(
        from step: (logits: MLXArray, fused: MLXArray), accepted: Int
    ) {
        let bonus = Swift.min(accepted, step.logits.dim(1) - 1)
        lastLogits = step.logits[0..., bonus ..< (bonus + 1), 0...]
        guard step.fused.ndim >= 2, step.fused.dim(1) > bonus else { return }
        if fullContext {
            // Rows 0...bonus are the anchor and the accepted drafts: all
            // committed, all new context for the drafter.
            lastHidden = step.fused[0..., 0 ..< (bonus + 1), 0...]
        } else {
            lastHidden = step.fused[0..., bonus ..< (bonus + 1), 0...]
        }
    }

    /// Drop rejected drafts. Target models use the installed rollback, which
    /// also rewinds GDN spec capture. Hook taps restore the snapshot instead.
    private mutating func undoVerify(specWidth: Int, nRejected: Int) {
        if hooks != nil {
            restoreMainCache()
            return
        }
        target?.dflashRollback(cache: mainCache, nRejected: nRejected, specWidth: specWidth)
    }

    private mutating func restoreMainCache() {
        if hooks?.trimRollback == true {
            // Recurrent slots back to the snapshot; attention caches drop the
            // verify rows by trim, which also rewinds QSA index keys.
            for (index, cache) in mainCache.enumerated() {
                if let (state, offset) = recurrentBackup[index], let arrays = cache as? ArraysCache {
                    arrays.state = state
                    arrays.offset = offset
                } else if !(cache is ArraysCache) {
                    _ = cache.trim(rollbackWidth)
                }
            }
            recurrentBackup = [:]
            rollbackWidth = 0
            return
        }
        guard cacheBackup.count == mainCache.count else { return }
        for index in mainCache.indices {
            var live = mainCache[index]
            let saved = cacheBackup[index]
            if let liveBase = live as? BaseKVCache, let savedBase = saved as? BaseKVCache {
                live.state = saved.state
                mainCache[index] = live
                liveBase.offset = savedBase.offset
            } else {
                // Flint's ring and the rec proxy are not BaseKVCache. Their
                // absolute offset lives in metaState and must be installed
                // before state, which keeps a larger offset when one is set.
                live.metaState = saved.metaState
                live.state = saved.state
                mainCache[index] = live
            }
        }
    }

    private mutating func replay(_ tokens: [Int]) -> (logits: MLXArray, fused: MLXArray) {
        guard !tokens.isEmpty else { return (lastLogits, lastHidden) }
        let ids = MLXArray(tokens.map { Int32($0) }, [1, tokens.count])
        let step = verify(ids)
        eval(step.logits, step.fused)
        return step
    }

    private mutating func denseStep() {
        let denseStart = Date()
        defer {
            if ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PROFILE"] == "1" {
                NovaMLXLog.info(String(format: "[DFlash] dense step %.1f ms", Date().timeIntervalSince(denseStart) * 1000))
            }
        }
        let verifyIds = MLXArray([Int32(pending)], [1, 1])
        let step = verify(verifyIds)
        var row = step.logits[0..., -1, 0...]
        row = processor?.process(logits: row) ?? row
        let token = argMax(row, axis: -1).item(Int.self)
        eval(step.fused)
        lastLogits = step.logits
        lastHidden = step.fused
        inspectVerify?(tokenCount, [token], step.logits, mainCache)
        pendingTokens.append(token)
        pending = token
        processor?.didSample(token: MLXArray([Int32(token)]))
        onSpeculationRound?(
            DFlashRoundStats(
                proposed: 0, accepted: 0, cap: 0,
                draftMs: 0, verifyMs: 0, acceptMs: 0, rollbackMs: 0
            )
        )
    }

    private func argmaxRows(_ logits: MLXArray) -> [Int] {
        if processor == nil {
            // One argmax over all rows and one host read, not one sync per row.
            return argMax(logits[0], axis: -1).asArray(Int32.self).map(Int.init)
        }
        var argmax = [Int]()
        let seq = logits.dim(1)
        for i in 0 ..< seq {
            var row = logits[0..., i, 0...]
            row = processor?.process(logits: row) ?? row
            argmax.append(argMax(row, axis: -1).item(Int.self))
        }
        return argmax
    }

    public mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }
        if pendingIndex >= pendingTokens.count {
            pendingTokens.removeAll(keepingCapacity: true)
            pendingIndex = 0
            speculateRound()
            if pendingTokens.isEmpty { return nil }
        }
        let token = pendingTokens[pendingIndex]
        pendingIndex += 1
        tokenCount += 1
        return token
    }
}

// MARK: - MTP

/// Target model that can embed, project, and score an MTP verify window.
public protocol MtpTarget: LanguageModel {
    func mtpEmbed(_ tokens: MLXArray) -> MLXArray
    func mtpLmHead(_ hidden: MLXArray) -> MLXArray
    func mtpHiddenAndLogits(_ tokens: MLXArray, cache: [KVCache]?) -> (
        hidden: MLXArray, logits: MLXArray
    )
}

/// Drafter head. DeepSeek V4 is both ``MtpTarget`` and ``MtpDrafter``.
///
/// These protocols are not MLXLMCommon's ``MTPDrafterModel``. Qwen greedy
/// verify uses that type and ``MTPSpeculativeTokenIterator``. Porting the
/// DeepSeek head onto ``MTPDrafterModel`` is a follow-up; until then Engine
/// must not run ``MtpTokenIterator``.
public protocol MtpDrafter: AnyObject {
    var mtpBlockSize: Int { get }
    func bindMtp(
        embed: @escaping (MLXArray) -> MLXArray,
        lmHead: @escaping (MLXArray) -> MLXArray
    )
    func mtpForward(tokenEmbed: MLXArray, hidden: MLXArray, cache: [KVCache]?) -> MLXArray
    func mtpNewCache(parameters: GenerateParameters?) -> [KVCache]
}

public enum MtpVerifyError: Error, Sendable, CustomStringConvertible {
    /// The old iterator sampled with ``TokenIterator`` and reported MTP.
    case engineStubDisabled

    public var description: String {
        "Nova MtpTokenIterator is disabled. It did not verify drafts. Qwen greedy uses MLXLMCommon.MTPSpeculativeTokenIterator."
    }
}

/// Disabled. Constructing it throws ``MtpVerifyError/engineStubDisabled``.
/// The previous body ignored the drafter and ran ordinary decode.
public struct MtpTokenIterator: TokenIteratorProtocol {
    public var maxTokens: Int? { nil }
    public var tokenCount: Int { 0 }
    public var promptPrefillTime: TimeInterval { 0 }
    public var state: LMOutput.State? { nil }

    public init(
        input: LMInput,
        target: any MtpTarget,
        drafter: any MtpDrafter,
        mainCache: [KVCache]? = nil,
        parameters: GenerateParameters,
        numDraftTokens: Int,
        processor: LogitProcessor? = nil
    ) throws {
        _ = input
        _ = target
        _ = drafter
        _ = mainCache
        _ = parameters
        _ = numDraftTokens
        _ = processor
        throw MtpVerifyError.engineStubDisabled
    }

    public mutating func next() -> Int? { nil }
}

// MARK: - Companion discovery

public func isDSparkDraftConfig(at modelDir: URL) -> Bool {
    DSparkConfig.isDSparkDraftConfig(at: modelDir)
}

public func isDFlashDraftConfig(at modelDir: URL) -> Bool {
    guard let json = modelConfigJSON(at: modelDir) else { return false }
    if DSparkConfig.isDSparkDraftConfig(jsonObject: json) { return false }
    let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
    if modelType.contains("dflash") { return true }
    let architectures = json["architectures"] as? [String] ?? []
    if architectures.contains(where: { $0.lowercased().contains("dflash") }) { return true }
    return json["dflash_config"] != nil
}

public func isMtpDraftConfig(at modelDir: URL) -> Bool {
    guard let json = modelConfigJSON(at: modelDir) else { return false }
    let modelType = (json["model_type"] as? String)?.lowercased() ?? ""
    if modelType == "qwen3_5_mtp" || modelType.hasSuffix("_mtp") { return true }
    let architectures = json["architectures"] as? [String] ?? []
    return architectures.contains { $0.lowercased().contains("mtp") }
}

public func checkpointHasMtpWeights(at modelDir: URL) -> Bool {
    if NovaMLXEngine.isMtpDraftConfig(at: modelDir) { return true }
    return weightMapKeys(at: modelDir).contains(where: isMtpWeightKey)
}

public func dsparkDraftCandidates(forMainId mainId: String) -> [String] {
    let name = modelLeaf(mainId)
    if name.contains("dspark") || name.contains("dflash") || name.contains("-mtp") {
        return []
    }
    if name.contains("deepseek-v4.1-flash") {
        return ["mlx-community/DeepSeek-V4.1-Flash-DSpark-drafter"]
    }
    return []
}

public func dflashDraftCandidates(forMainId mainId: String) -> [String] {
    let name = modelLeaf(mainId)
    // oMLX oQ quants (`…-oQ4e-mtp`) are chat models with an embedded head.
    let isHeadPack = name.contains("-mtp") && name.range(of: #"-oq\d"#, options: .regularExpression) == nil
    if name.contains("dflash") || isHeadPack || name.contains("dspark") {
        return []
    }
    if name.contains("qwen3.8-27b") || name.contains("qwen3_8-27b") {
        return ["incoai/Qwen3.8-27B-DFlash2"]
    }
    // Qwen4-35B-A3B: 4-bit MLX drafter first (oMLX's benchmark pick), then the
    // BF16 original. Same drafter for oQ / mlx-community / FP8 targets.
    if name.contains("qwen4-35b-a3b") || name.contains("qwen4_35b_a3b") {
        return [
            "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit",
            "RadixArk/Qwen4-35B-A3B-Dflash2",
        ]
    }
    return []
}

public func mtpDraftCandidates(forMainId mainId: String) -> [String] {
    let name = modelLeaf(mainId)
    if name.contains("-mtp") || name.contains("dflash") || name.contains("dspark") {
        return []
    }
    if name.contains("qwen3.8-27b") || name.contains("qwen3_8-27b") {
        return [
            "mlx-community/Qwen3.8-27B-MTP-4bit",
            "mlx-community/Qwen3.8-27B-MTP-8bit",
        ]
    }
    return []
}

private func modelLeaf(_ modelId: String) -> String {
    (modelId.split(separator: "/").last.map(String.init) ?? modelId).lowercased()
}

private func modelConfigJSON(at dir: URL) -> [String: Any]? {
    let url = dir.appendingPathComponent("config.json")
    guard let data = try? Data(contentsOf: url),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return nil }
    return json
}

private func weightMapKeys(at dir: URL) -> [String] {
    let url = dir.appendingPathComponent("model.safetensors.index.json")
    guard let data = try? Data(contentsOf: url),
          let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let map = json["weight_map"] as? [String: Any]
    else { return [] }
    return Array(map.keys)
}

private func isMtpWeightKey(_ key: String) -> Bool {
    let lower = key.lowercased()
    return lower.contains("mtp_layers") || lower.contains("mtp.") || lower.contains(".mtp")
        || lower.hasPrefix("mtp")
}

private func jsonInt(_ value: Any?) -> Int? {
    if let int = value as? Int { return int }
    if let number = value as? NSNumber { return number.intValue }
    return nil
}

private func jsonInts(_ value: Any?) -> [Int] {
    guard let array = value as? [Any] else { return [] }
    return array.compactMap { jsonInt($0) }
}

private func jsonFloat(_ value: Any?) -> Float? {
    if let value = value as? Float { return value }
    if let value = value as? Double { return Float(value) }
    if let value = value as? Int { return Float(value) }
    if let value = value as? NSNumber { return value.floatValue }
    return nil
}
