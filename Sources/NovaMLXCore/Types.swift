import CryptoKit
import Foundation
import Logging

public enum NovaMLX {}

public let version = "1.10.0"

public var buildTimestamp: String {
    AppBuildIdentity.current.stamp
}

public enum NovaMLXError: Error, LocalizedError {
    case modelNotFound(String)
    case modelLoadFailed(String, underlying: Error)
    case inferenceFailed(String)
    case configurationError(String)
    case cacheError(String)
    case apiError(String)
    case downloadFailed(String, underlying: Error)
    case unsupportedModel(String)
    case contextWindowExceeded(promptTokens: Int, maxTokens: Int, contextLength: Int)
    case insufficientMemory(neededMB: UInt64, availableMB: UInt64, modelId: String)
    case modelNotLoaded(String)
    /// Peer-relay fast-fail (X-No-Autoload): upstream weights not resident.
    /// The description is a WIRE CONTRACT — the tknet gateway skips
    /// reputation sampling on exactly "model not loaded". Never localize,
    /// never append the model id.
    case modelNotResident
    case modelLoadInProgress(modelId: String, etaSeconds: Int?)
    case mtpCompanionNotLoadable(String)
    case tieConversionFailed(String, String)
    case tieLayoutIncomplete(String, String)
    /// Capacity protection: a bounded queue (e.g. async video jobs) is full.
    /// Maps to HTTP 429.
    case tooManyRequests(String)
    /// Administrator turned off client auto-load for this model.
    case modelAutoloadDisabled(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let name): "Model not found: \(name)"
        case .modelLoadFailed(let name, let err): "Failed to load model '\(name)': \(err.localizedDescription)"
        case .inferenceFailed(let msg): "Inference failed: \(msg)"
        case .configurationError(let msg): "Configuration error: \(msg)"
        case .cacheError(let msg): "Cache error: \(msg)"
        case .apiError(let msg): "API error: \(msg)"
        case .downloadFailed(let url, let err): "Download failed for \(url): \(err.localizedDescription)"
        case .unsupportedModel(let name): "Unsupported model: \(name)"
        case .contextWindowExceeded(let promptTokens, let maxTokens, let contextLength):
            "Context window exceeded: prompt has \(promptTokens) tokens + max_tokens \(maxTokens) = \(promptTokens + maxTokens), but model context length is \(contextLength). Reduce your prompt or max_tokens."
        case .insufficientMemory(let neededMB, let availableMB, let modelId):
            "Insufficient memory to load '\(modelId)': need \(neededMB)MB but only \(availableMB)MB available under the current memory limit. Unload unused models, pin important ones, or increase maxProcessMemory."
        case .modelNotLoaded(let id):
            "Model '\(id)' is not loaded. Send the request again with auto-load enabled or use POST /admin/models/load first."
        case .modelNotResident:
            "model not loaded"
        case .modelLoadInProgress(let id, let eta):
            "Model '\(id)' is loading. Retry in approximately \(eta ?? 60) seconds."
        case .mtpCompanionNotLoadable(let id):
            "MTP companion '\(id)' cannot be loaded directly. Load the matching backbone instead; the MTP head attaches automatically."
        case .tieConversionFailed(let id, let reason):
            "TIE conversion failed for '\(id)': \(reason)"
        case .tieLayoutIncomplete(let id, let reason):
            "TIE layout for '\(id)' is incomplete (\(reason)). Remove the TIE layout and convert again."
        case .tooManyRequests(let msg):
            "Too many requests: \(msg)"
        case .modelAutoloadDisabled(let id):
            "Auto-load is off for '\(id)'. Ask an administrator to turn it on."
        }
    }

    public var retryAfter: Int? {
        if case .modelLoadInProgress(_, let eta) = self { return eta ?? 60 }
        return nil
    }
}

public enum QuantizationScheme: String, Codable, Sendable {
    case affine
}

public struct ModelIdentifier: Hashable, Codable, Sendable {
    public let id: String
    public let family: ModelFamily

    public init(id: String, family: ModelFamily) {
        self.id = id
        self.family = family
    }

    public var displayName: String { id }
}

public enum ModelFamily: String, Codable, Sendable, CaseIterable {
    case llama
    case mistral
    case phi
    case qwen
    case gemma
    case starcoder
    case claude
    case bailing
    case deepseek
    case glm
    case nemotron
    case hunyuan
    case hunyuan3d
    case gptOss
    case flint
    case whisper
    case qwen3Asr
    case qwen3Tts
    case dotsTts
    case stableDiffusion
    case flux
    case flux2
    case zImage
    case qwenImage
    case qwenImage21
    case mossImage
    case biRefNet
    case laya
    case other

    public init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = ModelFamily(rawValue: raw) ?? .other
    }
}

public enum ModelType: String, Codable, Sendable, CaseIterable {
    case llm
    case vlm
    case embedding
    case audio
    case image
    case threed
    case decision
}

/// Advertised capabilities for a model, surfaced via /v1/models under nova.capabilities.
public struct ModelCapabilities: Codable, Sendable, Equatable {
    public let reasoning: Bool
    public let thinking: Bool
    public let tools: Bool
    public let vision: Bool
    public let audio: Bool
    public let imageGeneration: Bool

    private enum CodingKeys: String, CodingKey {
        case reasoning, thinking, tools, vision, audio
        case imageGeneration = "image_generation"
    }

    public init(reasoning: Bool = false, thinking: Bool = false,
                tools: Bool = false, vision: Bool = false,
                audio: Bool = false, imageGeneration: Bool = false) {
        self.reasoning = reasoning
        self.thinking = thinking
        self.tools = tools
        self.vision = vision
        self.audio = audio
        self.imageGeneration = imageGeneration
    }
}

public struct ModelConfig: Codable, Sendable {
    public let identifier: ModelIdentifier
    public let modelType: ModelType
    public var hasLinearAttention: Bool
    public var contextLength: Int
    public var maxTokens: Int
    public var temperature: Double
    public var topP: Double
    public var repeatPenalty: Float
    public let repeatLastN: Int
    public let seed: UInt64?
    public let kvBits: Int?
    public let kvGroupSize: Int
    public var kvMemoryBytesPerToken: Int?
    public var topK: Int
    public var minP: Float
    public var frequencyPenalty: Float
    public var presencePenalty: Float

    public init(
        identifier: ModelIdentifier,
        modelType: ModelType = .llm,
        hasLinearAttention: Bool = false,
        contextLength: Int = 4096,
        maxTokens: Int = 2048,
        temperature: Double = 0.7,
        topP: Double = 0.9,
        repeatPenalty: Float = 1.0,
        repeatLastN: Int = 64,
        seed: UInt64? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int = 64,
        kvMemoryBytesPerToken: Int? = nil,
        topK: Int = 0,
        minP: Float = 0.0,
        frequencyPenalty: Float = 0,
        presencePenalty: Float = 0
    ) {
        self.identifier = identifier
        self.modelType = modelType
        self.hasLinearAttention = hasLinearAttention
        self.contextLength = contextLength
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.repeatPenalty = repeatPenalty
        self.repeatLastN = repeatLastN
        self.seed = seed
        self.kvBits = kvBits
        self.kvGroupSize = kvGroupSize
        self.kvMemoryBytesPerToken = kvMemoryBytesPerToken
        self.topK = topK
        self.minP = minP
        self.frequencyPenalty = frequencyPenalty
        self.presencePenalty = presencePenalty
    }
}

/// Parameters parsed from HuggingFace generation_config.json.
/// All fields optional — only values present in the file are populated.
public struct GenerationConfig: Codable, Sendable {
    public let temperature: Double?
    public let topP: Double?
    public let topK: Int?
    public let repetitionPenalty: Float?
    public let frequencyPenalty: Float?
    public let presencePenalty: Float?
    public let maxNewTokens: Int?

    private enum CodingKeys: String, CodingKey {
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case repetitionPenalty = "repetition_penalty"
        case frequencyPenalty = "frequency_penalty"
        case presencePenalty = "presence_penalty"
        case maxNewTokens = "max_new_tokens"
    }
}

public enum ResponseFormat: String, Codable, Sendable {
    case text
    case jsonObject = "json_object"
}

public struct ToolCallResult: Codable, Sendable {
    public let id: String
    public let functionName: String
    public let arguments: String

    public init(id: String, functionName: String, arguments: String) {
        self.id = id
        self.functionName = functionName
        self.arguments = arguments
    }
}

/// One incremental tool-call update. `started` carries the name.
/// `arguments` pieces concatenate to the finished call's arguments string.
public struct ToolCallDelta: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable {
        case started
        case arguments
    }

    public let kind: Kind
    public let index: Int
    public let id: String
    public let name: String?
    public let arguments: String?

    public init(
        kind: Kind,
        index: Int,
        id: String,
        name: String? = nil,
        arguments: String? = nil
    ) {
        self.kind = kind
        self.index = index
        self.id = id
        self.name = name
        self.arguments = arguments
    }
}

public struct InferenceRequest: @unchecked Sendable {
    public let id: UUID
    public let model: String
    public let messages: [ChatMessage]
    public let tools: [[String: Any]]?
    public let temperature: Double?
    public let maxTokens: Int?
    public let topP: Double?
    public let topK: Int?
    public let minP: Float?
    public let frequencyPenalty: Float?
    public let presencePenalty: Float?
    public let repetitionPenalty: Float?
    public let seed: UInt64?
    public let stream: Bool
    public let stop: [String]?
    public let sessionId: String?
    public let responseFormat: ResponseFormat?
    public let jsonSchemaDef: [String: Any]?
    public let regexPattern: String?
    public let gbnfGrammar: String?
    public let thinkingBudget: Int?
    public let enableThinking: Bool?
    /// When true, the chat template is asked to keep historical
    /// `reasoning_content` blocks in the rendered prompt (Qwen3.5/3.6's
    /// `preserve_thinking` Jinja kwarg). Templates that don't reference the
    /// variable ignore it via Jinja `is defined` semantics, so forwarding to
    /// non-Qwen families is safe.
    public let preserveThinking: Bool?
    /// Draft model ID for speculative decoding. If provided, the engine uses
    /// SpeculativeTokenIterator (draft-model verify) instead of plain autoregressive decode.
    /// Both models must share the same tokenizer.
    public let draftModel: String?
    /// Number of tokens the draft model proposes per speculation round (default: 4).
    public let numDraftTokens: Int?
    /// Native in-graph MTP. `nil` follows model settings (default on). `false` forces serial decode.
    public let useNativeMtp: Bool?
    /// DFlash2 / DSpark verify length. `nil` follows `NOVAMLX_ADAPTIVE_VERIFY`
    /// (default adaptive). `"fixed"` keeps the historical block. `"adaptive"`
    /// schedules the prefix from draft confidence.
    public let adaptiveVerify: String?
    /// Overrides the scheduler’s shortest prefix for this request.
    public let adaptiveVerifyMin: Int?
    /// Overrides the scheduler’s longest prefix for this request.
    public let adaptiveVerifyMax: Int?
    /// When true, compute log probabilities for sampled tokens and top-K alternatives.
    public let includeLogprobs: Bool
    /// Number of top logprobs to return per token (only used when includeLogprobs is true).
    public let topLogprobsCount: Int?
    /// The HTTP-layer request id (from `x-request-id` header) so the engine can
    /// finalize the matching `RequestLogEntry` on completion. Nil for requests
    /// that didn't come through the HTTP API (e.g. internal/playground calls).
    public let httpRequestId: String?
    /// Flint structural grammar: also constrain tools whose `strict` is not
    /// `true`. Default false. Other families ignore it.
    public let enforceToolSchemas: Bool
    /// Flint `tool_choice`. `nil` is `auto`. `none` drops tools. Any other
    /// value is rejected for family `.flint`.
    public let toolChoice: String?
    /// Flint rejects `false`. `nil` leaves the field omitted.
    public let parallelToolCalls: Bool?
    /// Flint rejects any value other than `false`. `nil` means omitted (`false`).
    public let storeCompletions: Bool?
    /// Flint grammar mode. `nil` and `"flint"` install structural grammar.
    /// `"none"` turns it off. Any other value is rejected.
    public let flintGrammar: String?
    /// Raw tools JSON so property key order survives `JSONSerialization`.
    public let toolsJSON: String?

    public init(
        id: UUID = UUID(),
        model: String,
        messages: [ChatMessage],
        tools: [[String: Any]]? = nil,
        temperature: Double? = nil,
        maxTokens: Int? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        minP: Float? = nil,
        frequencyPenalty: Float? = nil,
        presencePenalty: Float? = nil,
        repetitionPenalty: Float? = nil,
        seed: UInt64? = nil,
        stream: Bool = false,
        stop: [String]? = nil,
        sessionId: String? = nil,
        responseFormat: ResponseFormat? = nil,
        jsonSchemaDef: [String: Any]? = nil,
        regexPattern: String? = nil,
        gbnfGrammar: String? = nil,
        thinkingBudget: Int? = nil,
        enableThinking: Bool? = nil,
        preserveThinking: Bool? = nil,
        draftModel: String? = nil,
        numDraftTokens: Int? = nil,
        includeLogprobs: Bool = false,
        topLogprobsCount: Int? = nil,
        httpRequestId: String? = nil,
        useNativeMtp: Bool? = nil,
        adaptiveVerify: String? = nil,
        adaptiveVerifyMin: Int? = nil,
        adaptiveVerifyMax: Int? = nil,
        enforceToolSchemas: Bool = false,
        toolChoice: String? = nil,
        parallelToolCalls: Bool? = nil,
        storeCompletions: Bool? = nil,
        flintGrammar: String? = nil,
        toolsJSON: String? = nil
    ) {
        self.id = id
        self.model = model
        self.messages = messages
        self.tools = tools
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.frequencyPenalty = frequencyPenalty
        self.presencePenalty = presencePenalty
        self.repetitionPenalty = repetitionPenalty
        self.seed = seed
        self.stream = stream
        self.stop = stop
        self.sessionId = sessionId
        self.responseFormat = responseFormat
        self.jsonSchemaDef = jsonSchemaDef
        self.regexPattern = regexPattern
        self.gbnfGrammar = gbnfGrammar
        self.thinkingBudget = thinkingBudget
        self.enableThinking = enableThinking
        self.preserveThinking = preserveThinking
        self.draftModel = draftModel
        self.numDraftTokens = numDraftTokens
        self.includeLogprobs = includeLogprobs
        self.topLogprobsCount = topLogprobsCount
        self.httpRequestId = httpRequestId
        self.useNativeMtp = useNativeMtp
        self.adaptiveVerify = adaptiveVerify
        self.adaptiveVerifyMin = adaptiveVerifyMin
        self.adaptiveVerifyMax = adaptiveVerifyMax
        self.enforceToolSchemas = enforceToolSchemas
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
        self.storeCompletions = storeCompletions
        self.flintGrammar = flintGrammar
        self.toolsJSON = toolsJSON
    }

    /// Copy that keeps Flint request fields through model resolution, streaming,
    /// and draft-model injection.
    public func replacing(
        model: String? = nil,
        stream: Bool? = nil,
        draftModel: String? = nil,
        numDraftTokens: Int? = nil
    ) -> InferenceRequest {
        InferenceRequest(
            id: id,
            model: model ?? self.model,
            messages: messages,
            tools: tools,
            temperature: temperature,
            maxTokens: maxTokens,
            topP: topP,
            topK: topK,
            minP: minP,
            frequencyPenalty: frequencyPenalty,
            presencePenalty: presencePenalty,
            repetitionPenalty: repetitionPenalty,
            seed: seed,
            stream: stream ?? self.stream,
            stop: stop,
            sessionId: sessionId,
            responseFormat: responseFormat,
            jsonSchemaDef: jsonSchemaDef,
            regexPattern: regexPattern,
            gbnfGrammar: gbnfGrammar,
            thinkingBudget: thinkingBudget,
            enableThinking: enableThinking,
            preserveThinking: preserveThinking,
            draftModel: draftModel ?? self.draftModel,
            numDraftTokens: numDraftTokens ?? self.numDraftTokens,
            includeLogprobs: includeLogprobs,
            topLogprobsCount: topLogprobsCount,
            httpRequestId: httpRequestId,
            useNativeMtp: useNativeMtp,
            adaptiveVerify: adaptiveVerify,
            adaptiveVerifyMin: adaptiveVerifyMin,
            adaptiveVerifyMax: adaptiveVerifyMax,
            enforceToolSchemas: enforceToolSchemas,
            toolChoice: toolChoice,
            parallelToolCalls: parallelToolCalls,
            storeCompletions: storeCompletions,
            flintGrammar: flintGrammar,
            toolsJSON: toolsJSON
        )
    }

    /// Native in-graph MTP and companion MTP auto-inject. `nil` means on.
    public var allowsMtp: Bool { useNativeMtp != false }
}

/// Cooperative cancel for work that is not an LLM request id, such as one
/// in-flight image generation.
public final class ImageRunControl: @unchecked Sendable {
    public static let shared = ImageRunControl()
    private let lock = NSLock()
    private var cancelled = false

    public func reset() {
        lock.lock()
        cancelled = false
        lock.unlock()
    }

    public func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    public var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }
}

public struct ChatMessage: Codable, Sendable {
    public enum Role: String, Codable, Sendable {
        case system
        case developer
        case user
        case assistant
        case tool
    }

    public let role: Role
    public let content: String?
    public let images: [String]?
    public let name: String?
    public let toolCallId: String?
    // TODO(novamlx-tool-fidelity): No isError field — Anthropic tool_result.is_error is dropped.
    // See AnthropicTypes.swift AnthropicContentBlock.
    public let toolCalls: [ToolCallResult]?
    /// Assistant `reasoning_content` kept for the Flint chat template.
    public let reasoningContent: String?
    /// Original HTTP role. Flint rejects values outside the rec set.
    public let wireRole: String?

    public init(
        role: Role,
        content: String? = nil,
        images: [String]? = nil,
        name: String? = nil,
        toolCallId: String? = nil,
        toolCalls: [ToolCallResult]? = nil,
        reasoningContent: String? = nil,
        wireRole: String? = nil
    ) {
        self.role = role
        self.content = content
        self.images = images
        self.name = name
        self.toolCallId = toolCallId
        self.toolCalls = toolCalls
        self.reasoningContent = reasoningContent
        self.wireRole = wireRole
    }
}

public struct InferenceResult: Codable, Sendable {
    public let id: UUID
    public let model: String
    public let text: String
    public let toolCalls: [ToolCallResult]?
    public let tokensPerSecond: Double
    public let promptTokens: Int
    public let completionTokens: Int
    /// Prefix-cache hit length for this generation (worker-measured — the
    /// ONLY trusted source for cached-token billing; never parsed from the
    /// model body). 0 when no cache hit. For Flint this is `cached_prompt_tokens`.
    public let cachedTokens: Int
    /// Flint `common_prefix_tokens` from `select_prefix`. 0 for other families.
    public let commonPrefixTokens: Int
    public let finishReason: FinishReason
    public let tokenLogprobs: [Token]?
    /// Draft tokens the target scored (DFlash2 / DSpark `verified`). 0 when this
    /// request did not run that loop.
    public let draftTokensProposed: Int
    /// Greedy draft tokens kept from `draftTokensProposed`.
    public let draftTokensAccepted: Int
    /// `GenerateCompletionInfo.tokensPerSecond` (generation interval, prefill excluded
    /// when the runtime reports it that way). Nil when the info event did not run.
    public let decodeTokensPerSecond: Double?
    /// Learned per-position verify temperatures for this draft+target pair.
    /// Nil when the request was not DFlash2 / DSpark. Empty means the prior is still in use.
    public let adaptiveVerifyTemperatures: [Float]?

    public init(
        id: UUID,
        model: String,
        text: String,
        toolCalls: [ToolCallResult]? = nil,
        tokensPerSecond: Double,
        promptTokens: Int,
        completionTokens: Int,
        finishReason: FinishReason,
        tokenLogprobs: [Token]? = nil,
        cachedTokens: Int = 0,
        commonPrefixTokens: Int = 0,
        draftTokensProposed: Int = 0,
        draftTokensAccepted: Int = 0,
        decodeTokensPerSecond: Double? = nil,
        adaptiveVerifyTemperatures: [Float]? = nil
    ) {
        self.id = id
        self.model = model
        self.text = text
        self.toolCalls = toolCalls
        self.tokensPerSecond = tokensPerSecond
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedTokens = cachedTokens
        self.commonPrefixTokens = commonPrefixTokens
        self.finishReason = finishReason
        self.tokenLogprobs = tokenLogprobs
        self.draftTokensProposed = draftTokensProposed
        self.draftTokensAccepted = draftTokensAccepted
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.adaptiveVerifyTemperatures = adaptiveVerifyTemperatures
    }

    private enum CodingKeys: String, CodingKey {
        case id, model, text, toolCalls, tokensPerSecond, promptTokens, completionTokens
        case cachedTokens, commonPrefixTokens, finishReason, tokenLogprobs
        case draftTokensProposed, draftTokensAccepted, decodeTokensPerSecond
        case adaptiveVerifyTemperatures
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        model = try container.decode(String.self, forKey: .model)
        text = try container.decode(String.self, forKey: .text)
        toolCalls = try container.decodeIfPresent([ToolCallResult].self, forKey: .toolCalls)
        tokensPerSecond = try container.decode(Double.self, forKey: .tokensPerSecond)
        promptTokens = try container.decode(Int.self, forKey: .promptTokens)
        completionTokens = try container.decode(Int.self, forKey: .completionTokens)
        cachedTokens = try container.decodeIfPresent(Int.self, forKey: .cachedTokens) ?? 0
        commonPrefixTokens = try container.decodeIfPresent(Int.self, forKey: .commonPrefixTokens) ?? 0
        finishReason = try container.decode(FinishReason.self, forKey: .finishReason)
        tokenLogprobs = try container.decodeIfPresent([Token].self, forKey: .tokenLogprobs)
        draftTokensProposed = try container.decodeIfPresent(Int.self, forKey: .draftTokensProposed) ?? 0
        draftTokensAccepted = try container.decodeIfPresent(Int.self, forKey: .draftTokensAccepted) ?? 0
        decodeTokensPerSecond = try container.decodeIfPresent(Double.self, forKey: .decodeTokensPerSecond)
        adaptiveVerifyTemperatures = try container.decodeIfPresent([Float].self, forKey: .adaptiveVerifyTemperatures)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(model, forKey: .model)
        try container.encode(text, forKey: .text)
        try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
        try container.encode(tokensPerSecond, forKey: .tokensPerSecond)
        try container.encode(promptTokens, forKey: .promptTokens)
        try container.encode(completionTokens, forKey: .completionTokens)
        try container.encode(cachedTokens, forKey: .cachedTokens)
        try container.encode(commonPrefixTokens, forKey: .commonPrefixTokens)
        try container.encode(finishReason, forKey: .finishReason)
        try container.encodeIfPresent(tokenLogprobs, forKey: .tokenLogprobs)
        try container.encode(draftTokensProposed, forKey: .draftTokensProposed)
        try container.encode(draftTokensAccepted, forKey: .draftTokensAccepted)
        try container.encodeIfPresent(decodeTokensPerSecond, forKey: .decodeTokensPerSecond)
        try container.encodeIfPresent(adaptiveVerifyTemperatures, forKey: .adaptiveVerifyTemperatures)
    }
}

public enum FinishReason: String, Codable, Sendable {
    case stop
    case length
    case toolCalls = "tool_calls"
}

public struct TopLogprob: Codable, Sendable {
    public let tokenId: Int
    public let tokenText: String
    public let logprob: Float

    public init(tokenId: Int, tokenText: String, logprob: Float) {
        self.tokenId = tokenId
        self.tokenText = tokenText
        self.logprob = logprob
    }
}

/// A channel segment in GPT-OSS (Harmony) streaming output.
/// Used to expose raw channel boundaries (analysis, commentary, final) to clients.
public struct HarmonyChannel: Codable, Sendable {
    public let channel: String
    public let text: String

    public init(channel: String, text: String) {
        self.channel = channel
        self.text = text
    }
}

public struct Token: Codable, Sendable {
    public let id: Int
    public let text: String
    public let logprob: Float?
    public let topLogprobs: [TopLogprob]?
    public let finishReason: FinishReason?
    public let toolCall: ToolCallResult?
    /// Set while a tool call is still being assembled. Nil on text and on the
    /// finished `toolCall` token. Omitted from JSON when nil.
    public let toolDelta: ToolCallDelta?
    public let promptTokens: Int?
    /// Flint `cached_prompt_tokens` for this request. Nil on other families.
    public let cachedTokens: Int?
    /// Harmony channel metadata for GPT-OSS models. Nil for non-Harmony models.
    public let channels: [HarmonyChannel]?

    public init(
        id: Int, text: String, logprob: Float? = nil, topLogprobs: [TopLogprob]? = nil,
        finishReason: FinishReason? = nil, toolCall: ToolCallResult? = nil,
        toolDelta: ToolCallDelta? = nil, promptTokens: Int? = nil,
        cachedTokens: Int? = nil,
        channels: [HarmonyChannel]? = nil
    ) {
        self.id = id
        self.text = text
        self.logprob = logprob
        self.topLogprobs = topLogprobs
        self.finishReason = finishReason
        self.toolCall = toolCall
        self.toolDelta = toolDelta
        self.promptTokens = promptTokens
        self.cachedTokens = cachedTokens
        self.channels = channels
    }
}

/// Pre-emptive memory feasibility check for model loading.
/// Returned by `GET /admin/models` so the GUI can show badges before load attempt.
public struct MemoryFeasibility: Codable, Sendable {
    public let canLoad: Bool
    public let modelSizeMB: UInt64
    public let availableMB: UInt64
    public let gpuBudgetMB: UInt64
    public let reason: String?

    public init(canLoad: Bool, modelSizeMB: UInt64, availableMB: UInt64, gpuBudgetMB: UInt64, reason: String? = nil) {
        self.canLoad = canLoad
        self.modelSizeMB = modelSizeMB
        self.availableMB = availableMB
        self.gpuBudgetMB = gpuBudgetMB
        self.reason = reason
    }

    public static func evaluateSafetyMargin(estimatedBytes: UInt64) -> UInt64 {
        if estimatedBytes > 30 * 1_073_741_824 {
            return 5 * 1_073_741_824
        } else if estimatedBytes > 20 * 1_073_741_824 {
            return UInt64(Double(estimatedBytes) * 0.3)
        } else {
            return UInt64(Double(estimatedBytes) * 0.2)
        }
    }

    public static func evaluate(
        modelId: String,
        modelSizeBytes: UInt64,
        currentlyAvailableBytes: UInt64,
        gpuBudgetBytes: UInt64
    ) -> MemoryFeasibility {
        let modelMB = modelSizeBytes / 1_048_576
        let availableMB = currentlyAvailableBytes / 1_048_576
        let gpuMB = gpuBudgetBytes / 1_048_576
        let safetyMargin = evaluateSafetyMargin(estimatedBytes: modelSizeBytes)
        let neededBytes = modelSizeBytes + safetyMargin

        if neededBytes > gpuBudgetBytes {
            let neededMB = neededBytes / 1_048_576
            let physMB = ProcessInfo.processInfo.physicalMemory / 1_048_576
            return MemoryFeasibility(
                canLoad: false,
                modelSizeMB: modelMB,
                availableMB: availableMB,
                gpuBudgetMB: gpuMB,
                reason: "Model peak (\(neededMB)MB) exceeds GPU budget (\(gpuMB)MB). Try: sudo sysctl iogpu.wired_limit_mb=\(max(physMB - 2048, gpuMB + 30000))"
            )
        }

        return MemoryFeasibility(
            canLoad: true,
            modelSizeMB: modelMB,
            availableMB: availableMB,
            gpuBudgetMB: gpuMB
        )
    }
}

// MARK: - API Key Management

public enum UsageResetPeriod: String, Codable, Sendable, CaseIterable {
    case daily
    case weekly
    case monthly
    case never
}

public struct APIKey: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public var name: String
    public let keyHash: String
    public let keyPrefix: String
    public let keySuffix: String
    public let createdAt: Date
    public var expiresAt: Date?
    public var isEnabled: Bool

    public var rateLimitPerSecond: Double?
    public var rateLimitBurst: Int?
    public var allowedModels: [String]?
    public var allowedEndpoints: [String]?
    public var maxTokensPerPeriod: Int64?
    public var maxRequestsPerPeriod: Int64?
    public var usageResetPeriod: UsageResetPeriod

    public var usage: KeyUsage

    /// Stored backing for `isLegacyImport`. Defaults to `false`.
    /// Not included in `CodingKeys`, so existing JSON files decode without it
    /// and the legacy custom decoder leaves this at its default.
    public var isLegacyImportValue: Bool = false

    public struct KeyUsage: Codable, Sendable, Equatable {
        public var totalTokensUsed: Int64
        public var totalRequests: Int64
        public var lastUsedAt: Date?
        public var periodTokens: Int64
        public var periodRequests: Int64
        public var periodResetDate: String?
        public var perModelTokens: [String: Int64]

        public init(
            totalTokensUsed: Int64 = 0,
            totalRequests: Int64 = 0,
            lastUsedAt: Date? = nil,
            periodTokens: Int64 = 0,
            periodRequests: Int64 = 0,
            periodResetDate: String? = nil,
            perModelTokens: [String: Int64] = [:]
        ) {
            self.totalTokensUsed = totalTokensUsed
            self.totalRequests = totalRequests
            self.lastUsedAt = lastUsedAt
            self.periodTokens = periodTokens
            self.periodRequests = periodRequests
            self.periodResetDate = periodResetDate
            self.perModelTokens = perModelTokens
        }
    }

    public init(
        id: String = "key-\(UUID().uuidString)",
        name: String,
        keyHash: String,
        keyPrefix: String,
        keySuffix: String = "",
        createdAt: Date = Date(),
        expiresAt: Date? = nil,
        isEnabled: Bool = true,
        rateLimitPerSecond: Double? = nil,
        rateLimitBurst: Int? = nil,
        allowedModels: [String]? = nil,
        allowedEndpoints: [String]? = nil,
        maxTokensPerPeriod: Int64? = nil,
        maxRequestsPerPeriod: Int64? = nil,
        usageResetPeriod: UsageResetPeriod = .daily,
        usage: KeyUsage = KeyUsage()
    ) {
        self.id = id
        self.name = name
        self.keyHash = keyHash
        self.keyPrefix = keyPrefix
        self.keySuffix = keySuffix
        self.createdAt = createdAt
        self.expiresAt = expiresAt
        self.isEnabled = isEnabled
        self.rateLimitPerSecond = rateLimitPerSecond
        self.rateLimitBurst = rateLimitBurst
        self.allowedModels = allowedModels
        self.allowedEndpoints = allowedEndpoints
        self.maxTokensPerPeriod = maxTokensPerPeriod
        self.maxRequestsPerPeriod = maxRequestsPerPeriod
        self.usageResetPeriod = usageResetPeriod
        self.usage = usage
    }

    private enum CodingKeys: String, CodingKey { case id, name, keyHash, keyPrefix, keySuffix, createdAt, expiresAt, isEnabled, rateLimitPerSecond, rateLimitBurst, allowedModels, allowedEndpoints, maxTokensPerPeriod, maxRequestsPerPeriod, usageResetPeriod, usage }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        name = try c.decode(String.self, forKey: .name)
        keyHash = try c.decode(String.self, forKey: .keyHash)
        keyPrefix = try c.decode(String.self, forKey: .keyPrefix)
        keySuffix = (try? c.decode(String.self, forKey: .keySuffix)) ?? ""
        createdAt = try c.decode(Date.self, forKey: .createdAt)
        expiresAt = try c.decodeIfPresent(Date.self, forKey: .expiresAt)
        isEnabled = try c.decode(Bool.self, forKey: .isEnabled)
        rateLimitPerSecond = try c.decodeIfPresent(Double.self, forKey: .rateLimitPerSecond)
        rateLimitBurst = try c.decodeIfPresent(Int.self, forKey: .rateLimitBurst)
        allowedModels = try c.decodeIfPresent([String].self, forKey: .allowedModels)
        allowedEndpoints = try c.decodeIfPresent([String].self, forKey: .allowedEndpoints)
        maxTokensPerPeriod = try c.decodeIfPresent(Int64.self, forKey: .maxTokensPerPeriod)
        maxRequestsPerPeriod = try c.decodeIfPresent(Int64.self, forKey: .maxRequestsPerPeriod)
        usageResetPeriod = try c.decode(UsageResetPeriod.self, forKey: .usageResetPeriod)
        usage = try c.decode(KeyUsage.self, forKey: .usage)
    }

    public var isExpired: Bool {
        guard let expiresAt else { return false }
        return Date() > expiresAt
    }

    public var isActive: Bool { isEnabled && !isExpired }

    /// True if this key was imported from a legacy `api_keys.json` and has no
    /// recoverable raw plaintext token (its `rawKey` was set to a placeholder).
    public var isLegacyImport: Bool { isLegacyImportValue }

    public var maskedDisplay: String {
        if keySuffix.isEmpty {
            return keyPrefix + "••••••••••••••••••••"
        }
        let hexPart = String(keyPrefix.dropFirst(11))
        let maskLen = max(0, 64 - hexPart.count - keySuffix.count)
        return "sk-novamlx-" + hexPart + String(repeating: "•", count: maskLen) + keySuffix
    }

    public static func hashRawKey(_ rawKey: String) -> String {
        let data = Data(rawKey.utf8)
        let digest = SHA256.hash(data: data)
        return digest.compactMap { String(format: "%02x", $0) }.joined()
    }

    public static func generateRawKey() -> String {
        let bytes = (0..<32).map { _ in UInt8.random(in: 0...255) }
        let hex = bytes.compactMap { String(format: "%02x", $0) }.joined()
        return "sk-novamlx-\(hex)"
    }
}

public enum LoadPhase: String, Codable, Sendable {
    case queued
    case feasibilityChecking
    case evicting
    case convertingTIE
    case loadingWeights
    case warmingUp
    case ready
    case failed
}

/// On-disk TIE (SSD streaming) layout for a downloaded model.
public enum TieLayoutState: String, Codable, Sendable {
    case none
    case convertible
    case converting
    case ready
    case incomplete
}

public struct TieStatusInfo: Codable, Sendable {
    public let status: TieLayoutState
    public let message: String?
    public let fraction: Double?
    public let done: Int?
    public let total: Int?

    public init(
        status: TieLayoutState,
        message: String? = nil,
        fraction: Double? = nil,
        done: Int? = nil,
        total: Int? = nil
    ) {
        self.status = status
        self.message = message
        self.fraction = fraction
        self.done = done
        self.total = total
    }
}

public protocol TokenizerProtocol: Sendable {
    func encode(text: String) -> [Int]
    func decode(tokens: [Int]) -> String
    var vocabularySize: Int { get }
    var bosToken: String? { get }
    var eosToken: String? { get }
}

public protocol ModelProtocol: Sendable {
    var identifier: ModelIdentifier { get }
    var config: ModelConfig { get }
    func warmup() async throws
}

public protocol InferenceEngineProtocol: Sendable {
    func generate(_ request: InferenceRequest) async throws -> InferenceResult
    func stream(_ request: InferenceRequest) -> AsyncThrowingStream<Token, Error>
    func abort(requestId: UUID) async
    var isReady: Bool { get }
}

public protocol ModelRegistryProtocol: Sendable {
    func availableModels() async -> [ModelIdentifier]
    func loadModel(_ identifier: ModelIdentifier) async throws -> ModelProtocol
    func unloadModel(_ identifier: ModelIdentifier) async throws
    func isLoaded(_ identifier: ModelIdentifier) async -> Bool
}

public enum ProcessMemoryLimit: Codable, Sendable, Equatable {
    case auto
    case disabled
    case percent(Double)
    case bytes(UInt64)

    private static let _4GB: UInt64 = 4 * 1024 * 1024 * 1024
    private static let _8GB: UInt64 = 8 * 1024 * 1024 * 1024
    private static let _2GB: UInt64 = 2 * 1024 * 1024 * 1024

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self = Self.parse(raw)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .auto: try container.encode("auto")
        case .disabled: try container.encode("disabled")
        case .percent(let p): try container.encode("\(Int(p))%")
        case .bytes(let b):
            if b >= 1024 * 1024 * 1024 {
                try container.encode("\(b / (1024 * 1024 * 1024))GB")
            } else {
                try container.encode("\(b / (1024 * 1024))MB")
            }
        }
    }

    public static func parse(_ raw: String) -> Self {
        let trimmed = raw.trimmingCharacters(in: .whitespaces).lowercased()
        if trimmed == "auto" { return .auto }
        if trimmed == "disabled" || trimmed == "none" || trimmed == "off" { return .disabled }
        if trimmed.hasSuffix("%"), let p = Double(trimmed.dropLast()) {
            return .percent(min(max(p, 10), 90))
        }
        if trimmed.hasSuffix("gb"), let v = Double(trimmed.dropLast(2)) {
            return .bytes(UInt64(v * 1024 * 1024 * 1024))
        }
        if trimmed.hasSuffix("mb"), let v = Double(trimmed.dropLast(2)) {
            return .bytes(UInt64(v * 1024 * 1024))
        }
        if let v = UInt64(trimmed) { return .bytes(v) }
        return .auto
    }

    /// Resolve to concrete byte limit. Returns nil for .disabled.
    /// Result is capped at physMem - 4GB (absolute minimum reserve for macOS).
    public func resolveBytes(physicalRAM: UInt64 = UInt64(ProcessInfo.processInfo.physicalMemory)) -> UInt64? {
        switch self {
        case .auto:
            let reserve = max(Self._4GB, min(Self._8GB, physicalRAM / 5))
            let limit = physicalRAM > reserve ? physicalRAM - reserve : 0
            return min(limit, physicalRAM - Self._4GB)
        case .disabled:
            return nil
        case .percent(let p):
            let limit = UInt64(Double(physicalRAM) * p / 100.0)
            return min(limit, physicalRAM - Self._4GB)
        case .bytes(let b):
            return min(b, physicalRAM - Self._4GB)
        }
    }

    /// Hard limit = max(softLimit, physMem - 4GB). Always has a floor.
    public func resolveHardLimit(
        physicalRAM: UInt64 = UInt64(ProcessInfo.processInfo.physicalMemory)
    ) -> UInt64 {
        return physicalRAM > Self._4GB ? physicalRAM - Self._4GB : physicalRAM / 2
    }

    public var isAuto: Bool {
        if case .auto = self { return true }
        return false
    }
}

/// GPU + RAM envelopes for inference. On Apple Silicon both are slices of
/// unified memory: GPU is the MLX/Metal working set, RAM is the process ceiling.
/// A single loaded chat model (MTP companions ignored) automatically owns the
/// full envelope — there is no Exclusive toggle.
public enum ResourceLimits: Sendable {
    public static let bytesPerGB: UInt64 = 1024 * 1024 * 1024
    public static let minBytes: UInt64 = 4 * bytesPerGB
    public static let systemReserveBytes: UInt64 = 4 * bytesPerGB
    /// Safety bound only — admission is driven by GPU/RAM budget, not this cap.
    public static let safetyConcurrentCap = 128

    /// Qwen3.5 GatedDeltaNet and DFlash2 share module conv/recurrent state.
    /// Two overlapping `dflashVerify` calls reshape a mismatched conv output
    /// and SIGTRAP the worker (`mlx_reshape` → `ErrorHandler.dispatch`).
    public static func decodeConcurrencyCap(
        hasDraftModel: Bool,
        hasLinearAttention: Bool
    ) -> Int {
        if hasDraftModel || hasLinearAttention { return 1 }
        return safetyConcurrentCap
    }

    /// Soft ceiling for DFlash2. Prefill is chunked and GDN spec-capture is
    /// limited to the short verify window, so this is no longer the old 8192
    /// crash workaround. Vanilla decode is used above this.
    public static let dflashMaxPromptTokens = 131_072

    /// Prefill chunk for hybrid GDN (Qwen3.5/3.8). Each chunk re-reads the
    /// full 8-bit weight set (~28GB on Qwen3.8-27B), so a 512-token stride
    /// turns 16k into ~32 weight passes. 32k covers a 16k prompt in one
    /// forward (plus the iterator's reserved last token).
    public static let hybridPrefillStepSize = 32768

    /// Qwen family default is `kvBits=4` with `quantizedKVStart=0`, which
    /// runs quantized attention for the entire prefill. Hybrid models only
    /// have KV on 1/4 of layers; flash SDPA until this offset is far cheaper
    /// than 4-bit attention against a growing 16k cache.
    public static let hybridQuantizedKVStart = 32768

    public static func prefillStepSize(hasLinearAttention: Bool, familyDefault: Int) -> Int {
        if hasLinearAttention { return max(familyDefault, hybridPrefillStepSize) }
        return familyDefault
    }

    public static func isAutoExclusive(chatModelCount: Int) -> Bool {
        chatModelCount <= 1
    }

    public static func bytesToGB(_ bytes: UInt64) -> Double {
        Double(bytes) / Double(bytesPerGB)
    }

    public static func gbToBytes(_ gb: Double) -> UInt64 {
        UInt64(max(0, gb) * Double(bytesPerGB))
    }

    public static func formatGB(_ gb: Double) -> String {
        "\(Int(gb.rounded()))GB"
    }

    public static func sliderMaxGB(
        physicalRAM: UInt64 = UInt64(ProcessInfo.processInfo.physicalMemory)
    ) -> Double {
        let maxBytes = physicalRAM > systemReserveBytes
            ? physicalRAM - systemReserveBytes
            : physicalRAM / 2
        return max(4, bytesToGB(maxBytes))
    }

    public static func sliderMinGB() -> Double { 4 }

    /// Resolve a `ProcessMemoryLimit` string to bytes. `recommendedGpuBytes`
    /// (Metal working set) is used only for GPU `"auto"`.
    public static func resolvedBytes(
        raw: String,
        physicalRAM: UInt64 = UInt64(ProcessInfo.processInfo.physicalMemory),
        recommendedGpuBytes: UInt64? = nil
    ) -> UInt64 {
        let parsed = ProcessMemoryLimit.parse(raw)
        let cap = physicalRAM > systemReserveBytes
            ? physicalRAM - systemReserveBytes
            : physicalRAM / 2
        switch parsed {
        case .auto:
            if let rec = recommendedGpuBytes, rec > 0 {
                return min(max(rec, minBytes), cap)
            }
            return parsed.resolveBytes(physicalRAM: physicalRAM) ?? cap
        case .disabled:
            return cap
        case .percent, .bytes:
            return parsed.resolveBytes(physicalRAM: physicalRAM) ?? cap
        }
    }

    public static func clampedGpuBytes(gpu: UInt64, ram: UInt64) -> UInt64 {
        min(max(gpu, minBytes), ram)
    }

    public static func kvHeadroomPercent(autoExclusive: Bool) -> Int {
        autoExclusive ? 5 : 10
    }

    public static func cacheLimitBytes(gpuLimit: UInt64, autoExclusive: Bool) -> Int {
        if autoExclusive {
            let target = gpuLimit / 4
            let floor = 512 * bytesPerGB / 1024
            // 16k GDN KV is ~4GB at 256KB/token; a 4GB ceiling thrashes the
            // Metal cache during decode and kills the worker with no IPS.
            let ceiling = 16 * bytesPerGB
            return Int(max(floor, min(target, ceiling)))
        }
        return Int(512 * bytesPerGB / 1024)
    }

    /// Hub/MTP draft ids are not counted as a loaded chat model for auto-exclusive.
    /// oMLX oQ quants (`Qwen4-35B-A3B-oQ4e-mtp`) are full models that carry an
    /// embedded MTP head, not head packs, so an `-oQ<bits>` segment exempts them.
    public static func isMtpModelId(_ id: String) -> Bool {
        let leaf = id.split(separator: "/").last.map(String.init) ?? id
        if leaf.range(of: #"-oQ\d"#, options: .regularExpression) != nil { return false }
        let name = leaf.uppercased()
        return name.contains("-MTP-") || name.contains("-MTP_") || name.hasSuffix("-MTP")
    }

    /// DFlash2 block-diffusion draft ids (e.g. `incoai/Qwen3.8-27B-DFlash2`).
    public static func isDFlashModelId(_ id: String) -> Bool {
        let name = (id.split(separator: "/").last.map(String.init) ?? id).uppercased()
        return name.contains("DFLASH")
    }

    /// DeepSeek DSpark speculative drafter (V4.1 Flash companion).
    public static func isDSparkModelId(_ id: String) -> Bool {
        let name = (id.split(separator: "/").last.map(String.init) ?? id).uppercased()
        return name.contains("DSPARK")
    }

    /// Draft companions cannot be opened in Playground or counted as chat models.
    public static func isCompanionDraftModelId(_ id: String) -> Bool {
        isMtpModelId(id) || isDFlashModelId(id) || isDSparkModelId(id)
    }
}

public struct AutoLoadConfig: Codable, Sendable {
    public var enabled: Bool
    public var evictOnConflict: Bool
    public var allowDownload: Bool
    public var coldLoadTimeoutSeconds: Double
    public var coldLoadTimeoutMaxSeconds: Double
    public var coldLoadTimeoutMultiplier: Double
    public var defaultTTLSecondsAfterAutoLoad: Double?
    public var emitProgressEvents: Bool

    public init(
        enabled: Bool = true,
        evictOnConflict: Bool = true,
        allowDownload: Bool = false,
        coldLoadTimeoutSeconds: Double = 180,
        coldLoadTimeoutMaxSeconds: Double = 600,
        coldLoadTimeoutMultiplier: Double = 3.0,
        defaultTTLSecondsAfterAutoLoad: Double? = 600,
        emitProgressEvents: Bool = false
    ) {
        self.enabled = enabled
        self.evictOnConflict = evictOnConflict
        self.allowDownload = allowDownload
        self.coldLoadTimeoutSeconds = coldLoadTimeoutSeconds
        self.coldLoadTimeoutMaxSeconds = coldLoadTimeoutMaxSeconds
        self.coldLoadTimeoutMultiplier = coldLoadTimeoutMultiplier
        self.defaultTTLSecondsAfterAutoLoad = defaultTTLSecondsAfterAutoLoad
        self.emitProgressEvents = emitProgressEvents
    }
}

public struct ServerConfig: Codable, Sendable {
    public let host: String
    public let port: Int
    public let adminPort: Int
    public let maxConcurrentRequests: Int
    public let requestTimeout: TimeInterval
    public let contextScalingTarget: Int?
    public let tlsCertPath: String?
    public let tlsKeyPath: String?
    public let tlsKeyPassword: String?
    public let maxRequestSizeMB: Double
    public let maxProcessMemory: String
    /// MLX/Metal working-set ceiling (`auto` / `70%` / `48GB`). Clamped to RAM.
    public let maxGpuMemory: String
    /// Operational kill switch for the prefix cache subsystem.
    /// When `false`, no SSD cache directories are created, no `fetchPrefix`
    /// or `storeCache` calls are issued, and `getOrCreatePrefixCacheManager`
    /// returns `nil` for every model.
    public let prefixCacheEnabled: Bool
    /// When `false` (default), only catalog-listed models may be downloaded.
    public let allowUnlistedDownloads: Bool
    /// When true, loading a chat LLM/VLM unloads other chat models (TTS/ASR/image stay).
    public let exclusiveAutoUnload: Bool
    /// Flint only. When true, structural grammar constrains tool arguments
    /// even for tools sent with `strict: false`. Default false.
    public let enforceToolSchemas: Bool
    public let autoLoad: AutoLoadConfig
    public let cluster: ClusterSettings?
    /// Ordered long-term prefix-cache roots. The first mounted, writable
    /// path wins. Nil leaves the choice to env / `prefix-cache-path` / the
    /// internal fallback. An absent external volume is not an error.
    public let prefixCacheRoots: [String]?
    /// Seconds a long-term prefix block stays on disk. Nil uses env, the
    /// settings file, or 24 hours.
    public let prefixCacheTTLSeconds: Double?
    /// Hot RAM budget in front of the long-term store, in bytes. Nil uses
    /// env, the settings file, or 256 MiB. `0` keeps the tier off.
    public let prefixCacheHotBytes: Int?
    /// Cap on the long-term prefix files, in bytes.
    public let prefixCacheMaxBytes: UInt64?

    public struct ClusterSettings: Codable, Sendable, Equatable {
        public let role: String
        public let coordinatorHost: String?
        public let coordinatorPort: Int?
        public let strategy: String?
        public let minLayersPerShard: Int?
        public let thunderbolt: ThunderboltSettings?

        public init(role: String, coordinatorHost: String? = nil, coordinatorPort: Int? = nil, strategy: String? = nil, minLayersPerShard: Int? = nil, thunderbolt: ThunderboltSettings? = nil) {
            self.role = role
            self.coordinatorHost = coordinatorHost
            self.coordinatorPort = coordinatorPort
            self.strategy = strategy
            self.minLayersPerShard = minLayersPerShard
            self.thunderbolt = thunderbolt
        }
    }

    public struct ThunderboltSettings: Codable, Sendable, Equatable {
        public let subnet: String?
        public let enforce: Bool?
        public let preferredInterfaces: [String]?
    }

    private enum CodingKeys: String, CodingKey {
        case host, port, adminPort, maxConcurrentRequests
        case requestTimeout, contextScalingTarget
        case tlsCertPath, tlsKeyPath, tlsKeyPassword, maxRequestSizeMB
        case maxProcessMemory
        case maxGpuMemory
        case prefixCacheEnabled
        case allowUnlistedDownloads
        case exclusiveAutoUnload
        case enforceToolSchemas = "enforce_tool_schemas"
        case autoLoad
        case cluster
        case prefixCacheRoots
        case prefixCacheTTLSeconds
        case prefixCacheHotBytes
        case prefixCacheMaxBytes
    }

    public init(
        host: String = "127.0.0.1",
        port: Int = 6590,
        adminPort: Int = 6591,
        maxConcurrentRequests: Int = 16,
        requestTimeout: TimeInterval = 300,
        contextScalingTarget: Int? = nil,
        tlsCertPath: String? = nil,
        tlsKeyPath: String? = nil,
        tlsKeyPassword: String? = nil,
        maxRequestSizeMB: Double = 100,
        maxProcessMemory: String = "auto",
        maxGpuMemory: String = "auto",
        prefixCacheEnabled: Bool = true,
        allowUnlistedDownloads: Bool = false,
        exclusiveAutoUnload: Bool = true,
        enforceToolSchemas: Bool = false,
        autoLoad: AutoLoadConfig = .init(),
        cluster: ClusterSettings? = nil,
        prefixCacheRoots: [String]? = nil,
        prefixCacheTTLSeconds: Double? = nil,
        prefixCacheHotBytes: Int? = nil,
        prefixCacheMaxBytes: UInt64? = nil
    ) {
        self.host = host
        self.port = port
        self.adminPort = adminPort
        self.maxConcurrentRequests = maxConcurrentRequests
        self.requestTimeout = requestTimeout
        self.contextScalingTarget = contextScalingTarget
        self.tlsCertPath = tlsCertPath
        self.tlsKeyPath = tlsKeyPath
        self.tlsKeyPassword = tlsKeyPassword
        self.maxRequestSizeMB = maxRequestSizeMB
        self.maxProcessMemory = maxProcessMemory
        self.maxGpuMemory = maxGpuMemory
        self.prefixCacheEnabled = prefixCacheEnabled
        self.allowUnlistedDownloads = allowUnlistedDownloads
        self.exclusiveAutoUnload = exclusiveAutoUnload
        self.enforceToolSchemas = enforceToolSchemas
        self.autoLoad = autoLoad
        self.cluster = cluster
        self.prefixCacheRoots = prefixCacheRoots
        self.prefixCacheTTLSeconds = prefixCacheTTLSeconds
        self.prefixCacheHotBytes = prefixCacheHotBytes
        self.prefixCacheMaxBytes = prefixCacheMaxBytes
    }

    public var isTLSEnabled: Bool { tlsCertPath != nil }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        host = try container.decodeIfPresent(String.self, forKey: .host) ?? "127.0.0.1"
        port = try container.decodeIfPresent(Int.self, forKey: .port) ?? 6590
        adminPort = try container.decodeIfPresent(Int.self, forKey: .adminPort) ?? 6591
        maxConcurrentRequests = try container.decodeIfPresent(Int.self, forKey: .maxConcurrentRequests) ?? 16
        requestTimeout = try container.decodeIfPresent(TimeInterval.self, forKey: .requestTimeout) ?? 300
        contextScalingTarget = try container.decodeIfPresent(Int.self, forKey: .contextScalingTarget)
        tlsCertPath = try container.decodeIfPresent(String.self, forKey: .tlsCertPath)
        tlsKeyPath = try container.decodeIfPresent(String.self, forKey: .tlsKeyPath)
        tlsKeyPassword = try container.decodeIfPresent(String.self, forKey: .tlsKeyPassword)
        maxRequestSizeMB = try container.decodeIfPresent(Double.self, forKey: .maxRequestSizeMB) ?? 100
        maxProcessMemory = try container.decodeIfPresent(String.self, forKey: .maxProcessMemory) ?? "auto"
        maxGpuMemory = try container.decodeIfPresent(String.self, forKey: .maxGpuMemory) ?? "auto"
        prefixCacheEnabled = try container.decodeIfPresent(Bool.self, forKey: .prefixCacheEnabled) ?? true
        allowUnlistedDownloads = try container.decodeIfPresent(Bool.self, forKey: .allowUnlistedDownloads) ?? false
        exclusiveAutoUnload = try container.decodeIfPresent(Bool.self, forKey: .exclusiveAutoUnload) ?? true
        enforceToolSchemas = try container.decodeIfPresent(Bool.self, forKey: .enforceToolSchemas) ?? false
        autoLoad = try container.decodeIfPresent(AutoLoadConfig.self, forKey: .autoLoad) ?? .init()
        cluster = try container.decodeIfPresent(ClusterSettings.self, forKey: .cluster)
        prefixCacheRoots = try container.decodeIfPresent([String].self, forKey: .prefixCacheRoots)
        prefixCacheTTLSeconds = try container.decodeIfPresent(Double.self, forKey: .prefixCacheTTLSeconds)
        prefixCacheHotBytes = try container.decodeIfPresent(Int.self, forKey: .prefixCacheHotBytes)
        prefixCacheMaxBytes = try container.decodeIfPresent(UInt64.self, forKey: .prefixCacheMaxBytes)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(host, forKey: .host)
        try container.encode(port, forKey: .port)
        try container.encode(adminPort, forKey: .adminPort)
        try container.encode(maxConcurrentRequests, forKey: .maxConcurrentRequests)
        try container.encode(requestTimeout, forKey: .requestTimeout)
        try container.encodeIfPresent(contextScalingTarget, forKey: .contextScalingTarget)
        try container.encodeIfPresent(tlsCertPath, forKey: .tlsCertPath)
        try container.encodeIfPresent(tlsKeyPath, forKey: .tlsKeyPath)
        try container.encodeIfPresent(tlsKeyPassword, forKey: .tlsKeyPassword)
        try container.encode(maxRequestSizeMB, forKey: .maxRequestSizeMB)
        try container.encode(maxProcessMemory, forKey: .maxProcessMemory)
        try container.encode(maxGpuMemory, forKey: .maxGpuMemory)
        try container.encode(prefixCacheEnabled, forKey: .prefixCacheEnabled)
        try container.encode(allowUnlistedDownloads, forKey: .allowUnlistedDownloads)
        try container.encode(exclusiveAutoUnload, forKey: .exclusiveAutoUnload)
        try container.encode(enforceToolSchemas, forKey: .enforceToolSchemas)
        try container.encode(autoLoad, forKey: .autoLoad)
        try container.encodeIfPresent(cluster, forKey: .cluster)
        try container.encodeIfPresent(prefixCacheRoots, forKey: .prefixCacheRoots)
        try container.encodeIfPresent(prefixCacheTTLSeconds, forKey: .prefixCacheTTLSeconds)
        try container.encodeIfPresent(prefixCacheHotBytes, forKey: .prefixCacheHotBytes)
        try container.encodeIfPresent(prefixCacheMaxBytes, forKey: .prefixCacheMaxBytes)
    }

    public func scaleTokenCount(_ count: Int, modelContextWindow: Int) -> Int {
        guard let target = contextScalingTarget, target > 0, modelContextWindow > 0 else { return count }
        return Int(Double(count) * Double(target) / Double(modelContextWindow))
    }
}

public struct SystemStats: Sendable {
    public let cpuUsage: Double
    public let memoryUsed: UInt64
    public let memoryTotal: UInt64
    public let gpuMemoryUsed: UInt64
    public let activeRequests: Int
    public let tokensPerSecond: Double
    public let uptime: TimeInterval

    public init(
        cpuUsage: Double = 0,
        memoryUsed: UInt64 = 0,
        memoryTotal: UInt64 = 0,
        gpuMemoryUsed: UInt64 = 0,
        activeRequests: Int = 0,
        tokensPerSecond: Double = 0,
        uptime: TimeInterval = 0
    ) {
        self.cpuUsage = cpuUsage
        self.memoryUsed = memoryUsed
        self.memoryTotal = memoryTotal
        self.gpuMemoryUsed = gpuMemoryUsed
        self.activeRequests = activeRequests
        self.tokensPerSecond = tokensPerSecond
        self.uptime = uptime
    }

    public var memoryUsagePercent: Double {
        guard memoryTotal > 0 else { return 0 }
        return Double(memoryUsed) / Double(memoryTotal) * 100
    }
}

// MARK: - Download Management

public enum DownloadStatus: Sendable, Equatable {
    case pending
    case downloading
    case completed
    case failed
}

public struct DownloadTaskInfo: Sendable {
    public let repoId: String
    public var taskId: String?
    /// Client attempt. A newer source switch invalidates the previous one.
    public var attempt: String?
    public var status: DownloadStatus
    public var progress: Double
    public var downloadedBytes: Int64
    public var totalBytes: Int64
    public var errorMessage: String?
    public let startedAt: Date
    public var fileProgresses: [FileDownloadInfo]
    /// Mirror this row is actually using. Nil until the attempt starts.
    public var endpoint: String?

    public init(repoId: String) {
        self.repoId = repoId
        self.taskId = nil
        self.attempt = nil
        self.status = .pending
        self.progress = 0
        self.downloadedBytes = 0
        self.totalBytes = 0
        self.errorMessage = nil
        self.startedAt = Date()
        self.fileProgresses = []
        self.endpoint = nil
    }

    /// Status updates apply only to the attempt this row started. An older
    /// task for the same repo must not mark the new source complete.
    public func acceptsPoll(taskId remoteTaskId: String?) -> Bool {
        guard let taskId, let remoteTaskId, !remoteTaskId.isEmpty else { return false }
        return taskId == remoteTaskId
    }

    public var isActive: Bool { status == .downloading || status == .pending }
}

/// Lightweight per-file progress info for the Downloads activity list.
public struct FileDownloadInfo: Sendable, Identifiable, Codable {
    public var id: String { filename }
    public let filename: String
    public var downloadedBytes: Int64
    public var totalBytes: Int64
    public var status: String  // "downloading", "completed", "failed", "waiting"

    /// The actual resolve URL being used for this file (important for ModelScope / custom mirrors)
    public var currentURL: String?

    /// Current retry attempt (0-based)
    public var retryCount: Int = 0

    /// Whether this download is using HTTP Range for resume
    public var isResuming: Bool = false

    /// Current speed in bytes per second (updated by the download engine)
    public var speed: Double = 0

    /// Seconds since the last byte was received. nil before the first byte
    /// arrives (Connecting phase). Drives "Stalled" detection in the UI.
    public var secondsSinceLastByte: Double? = nil

    public init(
        filename: String,
        downloadedBytes: Int64 = 0,
        totalBytes: Int64 = 0,
        status: String = "waiting",
        currentURL: String? = nil,
        retryCount: Int = 0,
        isResuming: Bool = false,
        speed: Double = 0,
        secondsSinceLastByte: Double? = nil
    ) {
        self.filename = filename
        self.downloadedBytes = downloadedBytes
        self.totalBytes = totalBytes
        self.status = status
        self.currentURL = currentURL
        self.retryCount = retryCount
        self.isResuming = isResuming
        self.speed = speed
        self.secondsSinceLastByte = secondsSinceLastByte
    }
}

// MARK: - tknet.ai Model Types

public struct TknetModel: Codable, Sendable {
    public let id: String
    public let object: String
    public let created: TimeInterval?
    public let ownedBy: String?
    public let pricing: Pricing?
    public let tags: [String]

    public struct Pricing: Codable, Sendable {
        public let inputPricePerMillion: Double?
        public let outputPricePerMillion: Double?

        enum CodingKeys: String, CodingKey {
            case inputPricePerMillion = "input_price_per_million"
            case outputPricePerMillion = "output_price_per_million"
        }
    }
}
