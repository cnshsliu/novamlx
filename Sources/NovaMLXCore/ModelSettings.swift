import Foundation

public struct ModelSettings: Codable, Sendable, Equatable {
    public var maxContextWindow: Int?
    public var maxTokens: Int?
    public var temperature: Double?
    public var topP: Double?
    public var topK: Int?
    public var minP: Float?
    public var repetitionPenalty: Float?
    public var presencePenalty: Float?
    public var frequencyPenalty: Float?
    public var seed: UInt64?
    public var ttlSeconds: Int?
    public var modelTypeOverride: ModelType?
    public var modelAlias: String?
    public var isPinned: Bool
    public var isDefault: Bool
    public var displayName: String?
    public var description: String?
    public var kvBits: Int?
    public var kvGroupSize: Int?
    public var thinkingBudget: Int?
    public var kvMemoryBytesPerTokenOverride: Int?
    /// Native in-graph MTP. `nil`/true = use it when the checkpoint has MTP weights; false = serial decode.
    /// Opt-in models (see `NativeMtpPolicy`) read `nil` as off; the engine and the UI agree through it.
    public var nativeMtpEnabled: Bool?
    /// Remembered load-time answers for speculative companions, keyed by accelerator id.
    /// `true` loads it next time; `false` skips the prompt. Known-slower profiles still stay off.
    public var acceleratorChoices: [String: Bool]?
    /// Client auto-load. `nil` and `true` allow a request to load this model from disk.
    /// `false` leaves an unload in place and answers `model_autoload_disabled`.
    public var autoLoadEnabled: Bool?

    public init(
        maxContextWindow: Int? = nil,
        maxTokens: Int? = nil,
        temperature: Double? = nil,
        topP: Double? = nil,
        topK: Int? = nil,
        minP: Float? = nil,
        repetitionPenalty: Float? = nil,
        presencePenalty: Float? = nil,
        frequencyPenalty: Float? = nil,
        seed: UInt64? = nil,
        ttlSeconds: Int? = nil,
        modelTypeOverride: ModelType? = nil,
        modelAlias: String? = nil,
        isPinned: Bool = false,
        isDefault: Bool = false,
        displayName: String? = nil,
        description: String? = nil,
        kvBits: Int? = nil,
        kvGroupSize: Int? = nil,
        thinkingBudget: Int? = nil,
        kvMemoryBytesPerTokenOverride: Int? = nil,
        nativeMtpEnabled: Bool? = nil,
        acceleratorChoices: [String: Bool]? = nil,
        autoLoadEnabled: Bool? = nil
    ) {
        self.maxContextWindow = maxContextWindow
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.repetitionPenalty = repetitionPenalty
        self.presencePenalty = presencePenalty
        self.frequencyPenalty = frequencyPenalty
        self.seed = seed
        self.ttlSeconds = ttlSeconds
        self.modelTypeOverride = modelTypeOverride
        self.modelAlias = modelAlias
        self.isPinned = isPinned
        self.isDefault = isDefault
        self.displayName = displayName
        self.description = description
        self.kvBits = kvBits
        self.kvGroupSize = kvGroupSize
        self.thinkingBudget = thinkingBudget
        self.kvMemoryBytesPerTokenOverride = kvMemoryBytesPerTokenOverride
        self.nativeMtpEnabled = nativeMtpEnabled
        self.acceleratorChoices = acceleratorChoices
        self.autoLoadEnabled = autoLoadEnabled
    }

    /// Missing setting means allow, so existing models keep auto-load.
    public var allowsAutoLoad: Bool { autoLoadEnabled != false }

    private enum CodingKeys: String, CodingKey {
        case maxContextWindow = "max_context_window"
        case maxTokens = "max_tokens"
        case temperature, topP = "top_p", topK = "top_k", minP = "min_p", seed
        case repetitionPenalty = "repetition_penalty"
        case presencePenalty = "presence_penalty"
        case frequencyPenalty = "frequency_penalty"
        case ttlSeconds = "ttl_seconds"
        case modelTypeOverride = "model_type_override"
        case modelAlias = "model_alias"
        case isPinned = "is_pinned"
        case isDefault = "is_default"
        case displayName = "display_name"
        case description
        case kvBits = "kv_bits"
        case kvGroupSize = "kv_group_size"
        case thinkingBudget = "thinking_budget"
        case kvMemoryBytesPerTokenOverride = "kv_memory_bytes_per_token_override"
        case nativeMtpEnabled = "native_mtp"
        case acceleratorChoices = "accelerator_choices"
        case autoLoadEnabled = "auto_load"
    }

    public func applySamplingOverrides(to request: InferenceRequest) -> InferenceRequest {
        InferenceRequest(
            id: request.id,
            model: request.model,
            messages: request.messages,
            tools: request.tools,
            temperature: request.temperature ?? temperature,
            maxTokens: request.maxTokens ?? maxTokens,
            topP: request.topP ?? topP,
            topK: request.topK ?? topK,
            minP: request.minP ?? minP,
            frequencyPenalty: request.frequencyPenalty ?? frequencyPenalty,
            presencePenalty: request.presencePenalty ?? presencePenalty,
            repetitionPenalty: request.repetitionPenalty ?? repetitionPenalty,
            seed: request.seed ?? seed,
            stream: request.stream,
            stop: request.stop,
            sessionId: request.sessionId,
            responseFormat: request.responseFormat,
            jsonSchemaDef: request.jsonSchemaDef,
            regexPattern: request.regexPattern,
            gbnfGrammar: request.gbnfGrammar,
            thinkingBudget: request.thinkingBudget ?? thinkingBudget,
            enableThinking: request.enableThinking,
            preserveThinking: request.preserveThinking,
            draftModel: request.draftModel,
            numDraftTokens: request.numDraftTokens,
            includeLogprobs: request.includeLogprobs,
            topLogprobsCount: request.topLogprobsCount,
            httpRequestId: request.httpRequestId,
            useNativeMtp: request.useNativeMtp ?? nativeMtpEnabled,
            adaptiveVerify: request.adaptiveVerify,
            adaptiveVerifyMin: request.adaptiveVerifyMin,
            adaptiveVerifyMax: request.adaptiveVerifyMax,
            enforceToolSchemas: request.enforceToolSchemas,
            toolChoice: request.toolChoice,
            parallelToolCalls: request.parallelToolCalls,
            storeCompletions: request.storeCompletions,
            flintGrammar: request.flintGrammar,
            toolsJSON: request.toolsJSON
        )
    }
}
