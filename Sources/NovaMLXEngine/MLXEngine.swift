import Foundation
import CoreImage
import Cmlx
import MLX
import MLXNN
import MLXRandom
import MLXLLM
import MLXLMCommon
import MLXVLM
import NovaMLXCore
import NovaMLXUtils
import NovaMLXPrefixCache

public final class ModelContainer: @unchecked Sendable {
    public let identifier: ModelIdentifier
    public var config: ModelConfig
    public private(set) var mlxContainer: MLXLMCommon.ModelContainer?
    /// Releases the loaded model's compiled decode traces on the MLX thread at unload.
    nonisolated(unsafe) var compiledDecodeReleaser: (() -> Void)?
    public private(set) var tokenizer: Tokenizer?
    public private(set) var isLoaded: Bool
    /// In-graph MTP head is present (HyV4 / `MtpTarget` + `MtpDrafter`).
    /// The Nova verify iterator for that head is disabled; decode stays serial
    /// until the head is ported to MLXLMCommon `MTPDrafterModel`.
    public var hasNativeMtp = false
    /// The head is opt-in (`NativeMtpPolicy`): unset switch = off.
    public var nativeMtpOptIn = false
    /// Compiled single-token decode segments from mlx-swift-lm (0 = general path).
    public var compiledDecodeSegmentCount = 0
    public private(set) var wiredReservationTicket: WiredMemoryTicket?
    public var kvMemoryOverride: Int?
    /// Control tokens extracted from tokenizer.json + chat_template (e.g. "<|turn>", "<|im_end|>")
    public private(set) var controlTokens: [String] = []
    /// Whether this model uses thinking/reasoning tags (detected from chat_template)
    public private(set) var isThinkingModel: Bool = false
    /// Per-model-family chat template processor for control token handling
    public private(set) var chatTemplateProcessor: ChatTemplateProcessor?

    /// Flint finish stops loaded from `config.json` and `generation_config.json`
    /// `eos_token_id`, union the canonical four ids. Empty for other families.
    public private(set) var flintFinishStopIds: Set<Int> = []

    /// NovaMLX-TIE: tier-inference policy. Non-nil if model was loaded from a
    /// directory containing tier-manifest.json (produced by ExpertShardLayout).
    /// Phase 1: detected + logged but no runtime behavior change.
    public var tierPolicy: TieredOffloadPolicy?

    public init(identifier: ModelIdentifier, config: ModelConfig) {
        self.identifier = identifier
        self.config = config
        self.isLoaded = false
    }

    public func setFlintFinishStopIds(_ ids: Set<Int>) {
        flintFinishStopIds = ids
    }

    public func setLoaded(mlxContainer: MLXLMCommon.ModelContainer, tokenizer: Tokenizer) {
        self.mlxContainer = mlxContainer
        self.tokenizer = tokenizer
        self.isLoaded = true

        let modelDir = NovaMLXPaths.directory(forModelId:identifier.id)
        let chatTemplate = Self.loadChatTemplate(modelDir: modelDir)
        let addedTokens = Self.loadAddedTokens(modelDir: modelDir)

        // Select processor based on family + detected template format
        let processor = ChatTemplateProcessorRegistry.processor(
            family: identifier.family, chatTemplate: chatTemplate
        )
        self.chatTemplateProcessor = processor

        // Extract and refine control tokens via processor
        self.controlTokens = Self.extractControlTokensWithProcessor(
            processor: processor, chatTemplate: chatTemplate, addedTokens: addedTokens
        )
        self.isThinkingModel = processor.isThinkingModel(chatTemplate: chatTemplate, addedTokens: addedTokens)

        if !controlTokens.isEmpty {
            NovaMLXLog.info("[ControlTokens] \(identifier.displayName): \(controlTokens)")
        }
        NovaMLXLog.info("[Engine] Model loaded: \(identifier.displayName)")
    }

    public func setWiredReservation(_ ticket: WiredMemoryTicket) {
        self.wiredReservationTicket = ticket
    }

    /// NovaMLX-TIE: register the tier policy with the universal TierHookCoordinator.
    /// Walks the model's module tree, finds every SwitchLinear (MoE) and Linear
    /// (dense) instance, derives layer indices from path, and stores contexts
    /// that the patched primitives consult at runtime.
    ///
    /// Works for ANY model — no per-class code. MoE models (Bailing, Qwen3-Next,
    /// DeepseekV3, V4, PhiMoE, ...) get expert-level streaming; dense models
    /// (Llama, Mistral, Gemma, Phi, Qwen-dense, ...) get layer-level streaming.
    /// Called by WorkerMain after tierPolicy is attached.
    public func applyTierPolicyToModel() async {
        guard let policy = tierPolicy else { return }
        guard let mlxContainer else { return }
        TierHookInstallator.installIfNeeded()
        // Wire Tier 1 budget to the wired-memory reservation. Tier 1 holds
        // lazy-loaded Linear/SwitchLinear weights in unified memory; budget =
        // reservation - safetyReserve (Tier 0 + KV cache come from reservation
        // too, so leave 2GB headroom).
        if let mb = ProcessInfo.processInfo.environment["NOVA_TIE_TIER1_MB"], let bytes = Int(mb), bytes > 0 {
            policy.weightManager.tier1BudgetBytes = Int64(bytes) * 1_048_576
            NovaMLXLog.info("[TIE] tier1BudgetBytes=\(mb)MB (NOVA_TIE_TIER1_MB)")
        } else if let ticket = wiredReservationTicket?.size, ticket > 4 * 1024 * 1024 * 1024 {
            // A reservation that covers tier 0 + KV + tier 1 sizes the budget; one
            // that only covers a small tier 0 (a streamed MoE) leaves the default.
            let safetyReserve: Int = 2 * 1024 * 1024 * 1024
            let budget = max(512 * 1024 * 1024, ticket - safetyReserve)  // floor 512MB
            policy.weightManager.tier1BudgetBytes = Int64(budget)
            NovaMLXLog.info("[TIE] tier1BudgetBytes=\(budget / 1024 / 1024)MB (from wired reservation \(ticket / 1024 / 1024)MB - 2GB safety)")
        }
        let modelBox = await mlxContainer.perform { context in SendableBox(context.model) }
        let strategy = policy.manifest.strategy
        let result = await TierHookCoordinator.shared.register(
            model: modelBox.value, policy: policy, strategy: strategy
        )
        NovaMLXLog.info("[TIE] applyTierPolicyToModel: strategy=\(strategy.rawValue), \(result.experts) SwitchLinear + \(result.linears) Linear registered")
        await loadTierShardParameters(policy: policy)
    }

    /// TIE hooks fill Linear and SwitchLinear modules from the shards as they fire.
    /// Everything else a layer shard holds has no hook and would stay at its random
    /// init: Ling's KDA conv kernels and the absorbed MLA `embed_q` / `unembed_out`
    /// (MultiLinear). Load those once, resident — they are small (tens of MB for
    /// the whole model) next to the experts they sit beside in the shards.
    private func loadTierShardParameters(policy: TieredOffloadPolicy) async {
        guard let mlxContainer, let entries = policy.manifest.layers, !entries.isEmpty else { return }
        let loaded = await mlxContainer.perform { context -> Int in
            guard let model = context.model as? Module else { return 0 }
            var hooked: Set<String> = []
            for (path, module) in model.leafModules().flattened() where module is Linear || module is SwitchLinear {
                hooked.insert(path)
            }
            var parameters: [String: MLXArray] = [:]
            var files = 0
            for entry in entries {
                guard let tensors = try? policy.weightManager.readLayer(layer: entry.layer) else { continue }
                files += 1
                for (name, tensor) in tensors {
                    // `module.weight` etc. belongs to a hooked Linear; anything else
                    // (conv kernel, MultiLinear array, bare A_log / dt_bias) is set
                    // under its own name.
                    let path: String
                    if let dot = name.lastIndex(of: "."),
                       [".weight", ".bias", ".scales", ".biases"].contains(String(name[dot...]))
                    {
                        path = String(name[..<dot])
                    } else {
                        path = name
                    }
                    if hooked.contains(path) { continue }
                    parameters[name] = tensor
                }
            }
            guard !parameters.isEmpty else { return 0 }
            model.update(parameters: ModuleParameters.unflattened(parameters))
            MLX.eval(parameters.values)
            return parameters.count
        }
        if loaded > 0 {
            NovaMLXLog.info("[TIE] loaded \(loaded) non-Linear shard tensors (conv kernels, absorbed projections) resident")
        }
    }

    public func unload() {
        // Compiled decode traces keep the weights alive in MLX's thread-local compile
        // cache until they are erased, and the erase only lands on the thread that
        // compiled them — the MLX executor thread. Release there first.
        let releaser = compiledDecodeReleaser
        compiledDecodeReleaser = nil
        if let releaser {
            MLXGPUExecutor.shared.sync { releaser() }
        }
        mlxContainer = nil
        tokenizer = nil
        isLoaded = false
        wiredReservationTicket = nil
        controlTokens = []
        NovaMLXLog.info("[Engine] Model unloaded: \(identifier.displayName)")
    }

    // MARK: - Control Token Extraction

    /// Extract control/special tokens from tokenizer.json added_tokens + chat_template
    public static func extractControlTokens(for modelId: String) -> [String] {
        let modelDir = NovaMLXPaths.directory(forModelId:modelId)
        var tokens = Set<String>()

        // 1. From tokenizer.json added_tokens where special=true
        let tokenizerPath = modelDir.appendingPathComponent("tokenizer.json")
        if let data = try? Data(contentsOf: tokenizerPath),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let added = json["added_tokens"] as? [[String: Any]] {
            for entry in added {
                if entry["special"] as? Bool == true,
                   let content = entry["content"] as? String,
                   content.hasPrefix("<") {
                    tokens.insert(content)
                }
            }
            // Also pick up <|xxx|> pattern tokens marked non-special (e.g. Qwen3.6 tool_call)
            // These are protocol-level tokens the model shouldn't emit outside tool-use mode
            for entry in added {
                if entry["special"] as? Bool == false,
                   let content = entry["content"] as? String,
                   content.hasPrefix("<|") && (content.hasSuffix("|>") || content.hasSuffix(">")) {
                    tokens.insert(content)
                }
            }
        }

        // 2. From chat_template: extract all <|xxx> and <|xxx|> patterns
        let template = loadChatTemplate(modelDir: modelDir)
        if let template {
            // Match <|xxx>, <|xxx|>, and <|/xxx> patterns
            if let regex = try? NSRegularExpression(pattern: "<\\|[a-zA-Z_/][a-zA-Z0-9_/]*\\|?>") {
                let nsRange = NSRange(template.startIndex..., in: template)
                for match in regex.matches(in: template, range: nsRange) {
                    if let range = Range(match.range, in: template) {
                        tokens.insert(String(template[range]))
                    }
                }
            }
        }

        // Generate close-tag variants: <|turn|> → <|/turn|>, <|/turn>
        // Models like Qwen3.6 output <|/turn> as close tags for <|turn|> open tags
        var closeVariants = Set<String>()
        for token in tokens {
            guard token.hasPrefix("<|") && !token.contains("/") else { continue }
            let inner: String
            if token.hasSuffix("|>") {
                inner = String(token.dropFirst(2).dropLast(2))
            } else if token.hasSuffix(">") {
                inner = String(token.dropFirst(2).dropLast(1))
            } else { continue }
            closeVariants.insert("<|/\(inner)|>")
            closeVariants.insert("<|/\(inner)>")
        }
        tokens.formUnion(closeVariants)

        // Refine turn markers: if template uses <|turn>role format (Qwen3.6 style),
        // bare <|turn> / <|turn|> are role prefixes, NOT end-of-turn signals.
        // Replace them with <|turn>user to only stop at the start of a new user turn,
        // allowing the model to generate <|turn>model (response turn) freely.
        if let template, template.contains("<|turn>") {
            let turnPrefixes: Set<String> = ["<|turn>", "<|turn|>"]
            if tokens.intersection(turnPrefixes).isEmpty == false {
                tokens.subtract(turnPrefixes)
                tokens.subtract(["<|/turn>", "<|/turn|>"])
                tokens.insert("<|turn>user")
            }
        }

        // Remove EOS/BOS/PAD/UNK — those are structural, not output separators
        tokens.remove("")

        // Harmony format (GPT-OSS): structural tokens are part of output format.
        // Only <|return|> should be a stop signal. <|channel|>, <|message|>, <|end|>, etc.
        // are generated by the model as part of its multi-channel output format.
        if let template, template.contains("<|channel|>") {
            tokens.subtract([
                "<|end|>", "<|channel|>", "<|message|>",
                "<|call|>", "<|constrain|>",
                "<|/end|>", "<|/channel|>", "<|/message|>",
                "<|/call|>", "<|/constrain|>",
            ])
        }

        // Exclude semantic content tags — parsed by ThinkingParser, not stream delimiters.
        // These mark thinking/response boundaries and carry meaning for the application
        // layer. They must pass through unfiltered so the frontend can parse them.
        //
        // Control tokens (<|turn|>, <|im_end|>, etc.) are protocol-level separators:
        // they trigger generation stop (TurnStopProcessor) and must NOT appear in output.
        // Semantic tags are the opposite: they SHOULD appear in output.
        //
        // Keep in sync with ThinkingParser.swift supported tag patterns.
        tokens.subtract([
            "<think", "</think",             // DeepSeek-R1, Qwen-thinking
            "<thinking", "</thinking",       // alternative format (Claude, some OS models)
            "<|begin_of_thought|>", "<|end_of_thought|>",   // Qwen3.6+
            "<|begin_of_think|>", "<|end_of_think|>",       // variant
        ])

        return tokens.sorted()
    }

    /// Extract control tokens using the per-family processor for refinement.
    private static func extractControlTokensWithProcessor(
        processor: ChatTemplateProcessor,
        chatTemplate: String?,
        addedTokens: [[String: Any]]
    ) -> [String] {
        var rawTokens = Set<String>()
        var templateTokens = Set<String>()

        // From tokenizer.json added_tokens
        for entry in addedTokens {
            if entry["special"] as? Bool == true,
               let content = entry["content"] as? String,
               content.hasPrefix("<") {
                rawTokens.insert(content)
            }
            if entry["special"] as? Bool == false,
               let content = entry["content"] as? String,
               content.hasPrefix("<|") && (content.hasSuffix("|>") || content.hasSuffix(">")) {
                rawTokens.insert(content)
            }
        }

        // From chat_template
        if let template = chatTemplate {
            templateTokens = SharedControlTokenLogic.extractTemplateTokens(from: template)
        }

        return processor.refineControlTokens(
            rawTokens: rawTokens,
            templateTokens: templateTokens,
            chatTemplate: chatTemplate,
            addedTokens: addedTokens
        )
    }

    /// Load added_tokens from tokenizer.json.
    private static func loadAddedTokens(modelDir: URL) -> [[String: Any]] {
        let tokenizerPath = modelDir.appendingPathComponent("tokenizer.json")
        guard let data = try? Data(contentsOf: tokenizerPath),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let added = json["added_tokens"] as? [[String: Any]] else {
            return []
        }
        return added
    }

    /// Detect if model uses thinking/reasoning tags by checking chat_template
    /// and tokenizer added_tokens (some models like Qwen3.6 use <|begin_of_thought|>
    /// in the tokenizer but not in the chat template).
    public static func detectThinkingModel(for modelId: String) -> Bool {
        let modelDir = NovaMLXPaths.directory(forModelId:modelId)
        let template = loadChatTemplate(modelDir: modelDir) ?? ""
        if template.contains("<think") || template.contains("</think")
            || template.contains("<thinking") || template.contains("</thinking") {
            return true
        }
        // Fallback: check tokenizer added_tokens for thinking markers
        // (Qwen3.6 uses <|begin_of_thought|> which is not in the chat template)
        let tokenizerPath = modelDir.appendingPathComponent("tokenizer.json")
        if let data = try? Data(contentsOf: tokenizerPath),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let added = json["added_tokens"] as? [[String: Any]] {
            for entry in added {
                if let content = entry["content"] as? String {
                    if content.contains("begin_of_thought") || content.contains("end_of_thought")
                        || content.contains("begin_of_think") || content.contains("end_of_think") {
                        return true
                    }
                }
            }
        }
        return false
    }

    /// Returns true when the chat template injects an opening thinking tag
    /// (`<think>\n` or similar) into the assistant generation prompt — meaning
    /// the model only generates the CLOSE tag (`</think>`).
    ///
    /// **Implicit (returns true)** — chat template literally contains
    /// `<think>\n` (or the `<thinking>` variant) inside the
    /// `add_generation_prompt` block. Model output stream looks like:
    /// `…thinking content…</think>…response…`. No opening tag in the model's
    /// output. Examples: real `mlx-community/Qwen3.6-*-4bit` quants (template
    /// emits `<think>\n` after `<|im_start|>assistant\n`); DeepSeek-R1.
    ///
    /// **Explicit (returns false)** — chat template injects no opening tag,
    /// OR the model's tokenizer carries the `<|begin_of_thought|>` /
    /// `<|end_of_thought|>` family-specific markers (in which case the model
    /// is expected to emit BOTH `<|begin_of_thought|>` and `<|end_of_thought|>`
    /// in its output stream — Qwen3.6 explicit-marker variants).
    ///
    /// **Why we don't classify by added_tokens shape alone:** `<think>` /
    /// `</think>` are routinely registered as added_tokens (so they decode
    /// atomically) on IMPLICIT models too — the chat template still injects
    /// the open tag as a prompt prefix. The presence of `<think>` as a token
    /// is a NECESSARY but NOT SUFFICIENT condition for explicit mode. The
    /// authoritative signal is the chat template, not the tokenizer.
    ///
    /// Pre-2026-05-05 implementation incorrectly treated `<think>` in
    /// `added_tokens` as proof of explicit mode, mis-classifying real-world
    /// `mlx-community/Qwen3.6-*-4bit` quants and routing all pre-close output
    /// to `responseContent` rather than `reasoning_content`.
    public static func isImplicitThinkingModel(for modelId: String) -> Bool {
        let modelDir = NovaMLXPaths.directory(forModelId:modelId)
        let template = loadChatTemplate(modelDir: modelDir) ?? ""

        // Step 1: explicit-marker family-specific tokens override everything.
        // If the tokenizer registers `<|begin_of_thought|>` / `<|end_of_thought|>`
        // (Qwen3.6 explicit variant), the model emits both markers. NOT implicit.
        let tokenizerPath = modelDir.appendingPathComponent("tokenizer.json")
        if let data = try? Data(contentsOf: tokenizerPath),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let added = json["added_tokens"] as? [[String: Any]] {
            for entry in added {
                guard let content = entry["content"] as? String else { continue }
                if content.contains("begin_of_thought") || content.contains("end_of_thought")
                    || content.contains("begin_of_think") || content.contains("end_of_think") {
                    NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): explicit family marker token \(content.prefix(40)) → false")
                    return false
                }
            }
        } else {
            NovaMLXLog.warning("[isImplicitThinkingModel] \(modelId): failed to load tokenizer.json from \(tokenizerPath.path)")
        }

        // Step 2: chat-template-driven detection. The template MUST contain
        // an opening `<think` / `<thinking` tag literal AND that literal must
        // be inside the `add_generation_prompt` block (i.e. emitted as part
        // of the prompt prefix, not part of message rendering).
        //
        // **Two byte-shapes to handle:**
        //  1. Real-world `tokenizer_config.json.chat_template` Jinja source —
        //     the `\n` after `<think>` is a Jinja literal escape sequence
        //     (preserved as 2 bytes: `\\` + `n`) until rendering time. So the
        //     template string contains the 11-byte sequence `'<think>\n'`
        //     where `\n` is BACKSLASH-N. Match: `"'<think>\\n'"`.
        //  2. Pre-rendered / fixture templates — `\n` is already a literal
        //     newline (1 byte `0x0A`). Match: `"'<think>"` followed by `'\n'`.
        //
        // Also accept double-quoted Jinja literals and the `<thinking>` family.
        // If `<think>` (with closing `>`) appears as a quoted Jinja literal in
        // the template AND no later `</think` close in the same string mode,
        // it's almost certainly an injection. We accept the simpler "quoted
        // open tag" check below as a sufficient proxy.
        let injectionLiterals: [String] = [
            "'<think>\\n'",     // Qwen3 / Qwen3.5 / Qwen3.6 mlx-community
            "\"<think>\\n\"",
            "'<thinking>\\n'",
            "\"<thinking>\\n\"",
            "'<think>'",        // some templates omit trailing \n
            "\"<think>\"",
            "'<thinking>'",
            "\"<thinking>\"",
            // Ling 3.x (Bailing V3) puts the newline BEFORE the tag:
            // `{{- '<role>ASSISTANT</role>' }}{%- if enable_thinking %}{{- '\n<think>' }}`.
            // The closing quote right after `>` keeps the closed form
            // `'\n<think></think>'` from counting as an open injection.
            "'\\n<think>'",
            "\"\\n<think>\"",
            "'\\n<thinking>'",
            "\"\\n<thinking>\"",
        ]
        var hasInjectedOpen = injectionLiterals.contains(where: { template.contains($0) })
        // Fixture / pre-rendered shape: actual newline after `<think>`.
        if !hasInjectedOpen {
            // Check for `<think>` followed by an actual newline byte. Use
            // String.range(of:) for clarity over manual byte-walking. This
            // handles the test-fixture style (Swift triple-quoted literal
            // where `\n` is interpreted at parse time).
            if template.contains("<think>\n") || template.contains("<thinking>\n")
                || template.contains("\n<think>") || template.contains("\n<thinking>") {
                hasInjectedOpen = true
            }
        }

        // An open-tag literal only counts as an INJECTION when it sits in the
        // generation-prompt block (emitted as a prompt prefix). Templates that
        // render `<think>…</think>` pairs inside message-history rendering —
        // e.g. Flint's `{% if m.reasoning_content %}<think>{{ … }}</think>`
        // — replay past reasoning for the model to read; they never open a
        // fresh think for the assistant, so the model is EXPLICIT. Scope the
        // search to the text after the `add_generation_prompt` conditional.
        if hasInjectedOpen {
            if let genRange = template.range(of: "add_generation_prompt") {
                let generationBlock = template[genRange.upperBound...]
                let injectedInGenerationBlock = injectionLiterals.contains {
                    generationBlock.contains($0)
                }
                    || generationBlock.contains("<think>\n")
                    || generationBlock.contains("<thinking>\n")
                    || generationBlock.contains("\n<think>")
                    || generationBlock.contains("\n<thinking>")
                if !injectedInGenerationBlock {
                    NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): `<think>` only in history rendering, generation block clean → false (explicit)")
                    return false
                }
            }
        }

        // Gate-direction check — only templates whose DEFAULT generation path
        // renders close-only are explicit. Resolve structurally which Jinja
        // branch holds the bare open injection and whether that branch is the
        // default. Whole-template substring matching got this wrong twice:
        // `enable_thinking is defined` (OFF-gate guarding the closed form,
        // default = open) and `enable_thinking is true` — which also matches
        // EfficientThink's default-ON `enable_thinking is undefined or
        // enable_thinking is true` reasoning-effort block that has nothing to
        // do with the injection point.
        //
        //  unsloth Qwen3 family: `{%- if enable_thinking is defined and
        //    enable_thinking is false %}<think>\n\n</think>{% else %}<think>\n`
        //    — open in the else branch of a default-FALSE condition → IMPLICIT.
        //  NovaMLX-TIE V4: `{%- if mode == 'thinking' %}<think>\n{% else %}
        //    </think>` — open in the if branch of a default-FALSE condition →
        //    EXPLICIT. A default-TRUE condition flips both.
        if hasInjectedOpen, let genRange = template.range(of: "add_generation_prompt") {
            let generationBlock = String(template[genRange.upperBound...])
            if let defaultOpen = Self.thinkInjectionDefaultOpen(
                inGenerationBlock: generationBlock, template: template), !defaultOpen
            {
                NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): open <think> only renders when a thinking-ON condition holds; default path renders close-only → false (explicit, chat mode)")
                return false
            }
        }

        if hasInjectedOpen {
            NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): template injects opening think tag → true (implicit)")
            return true
        }

        // Step 3: fallback — template references thinking tags but doesn't
        // appear to inject. Treat as explicit.
        let templateMentionsThink = template.contains("<think") || template.contains("<thinking")
        if templateMentionsThink {
            NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): template mentions think tag but no injection literal → false (explicit)")
            return false
        }

        // Step 4: no thinking format detected — not a thinking model.
        NovaMLXLog.info("[isImplicitThinkingModel] \(modelId): no thinking markers found → false")
        return false
    }

    /// Whether the bare `<think>` injection in the generation block renders on
    /// the DEFAULT path (before any thinking flag is passed). Returns nil when
    /// no bare open injection exists in this block.
    ///
    /// Walks the Jinja control tokens before the injection point to find the
    /// innermost enclosing conditional, then classifies its condition:
    ///  - injection in the `else` branch → renders when the condition is false
    ///  - injection in the `if`/`elif` branch → renders when it is true
    ///  - `is undefined or` / `is not false` conditions default to TRUE, all
    ///    others (undefined comparisons in Jinja) default to FALSE — except a bare
    ///    `enable_thinking` flag in a template that first sets it to true
    ///    (`{%- if enable_thinking is not defined %}{%- set enable_thinking = true %}`,
    ///    the Ling 3.x shape), which also defaults to TRUE.
    private static func thinkInjectionDefaultOpen(inGenerationBlock block: String, template: String) -> Bool? {
        // Quoted Jinja literals only; the closed forms `'<think>\n\n</think>'` and
        // `'\n<think></think>'` do not contain them: the closing quote never
        // follows the escape, and it never follows the tag directly in the second.
        let openLiterals = [
            "'<think>\\n'", "\"<think>\\n\"", "'<thinking>\\n'", "\"<thinking>\\n\"",
            "'<think>'", "\"<think>\"", "'<thinking>'", "\"<thinking>\"",
            "'\\n<think>'", "\"\\n<think>\"", "'\\n<thinking>'", "\"\\n<thinking>\"",
        ]
        guard let openRange = openLiterals.compactMap({ block.range(of: $0) })
            .min(by: { $0.lowerBound < $1.lowerBound }) else { return nil }
        let before = String(block[..<openRange.lowerBound])

        let tokenPattern = "\\{%-?\\s*(if\\s[^%]*|elif\\s[^%]*|else|endif)\\s*-?%\\}"
        guard let regex = try? NSRegularExpression(pattern: tokenPattern) else { return true }
        var stack: [(condition: String, sawElse: Bool)] = []
        let nsBefore = NSRange(before.startIndex..., in: before)
        regex.enumerateMatches(in: before, range: nsBefore) { match, _, _ in
            guard let match, let r = Range(match.range, in: before) else { return }
            let stmt = String(before[r]).lowercased()
            if stmt.contains("elif ") {
                if !stack.isEmpty { stack[stack.count - 1].sawElse = true }
                stack.append((stmt, false))
            } else if stmt.contains("if ") {
                stack.append((stmt, false))
            } else if stmt.contains("else") {
                if !stack.isEmpty { stack[stack.count - 1].sawElse = true }
            } else if stmt.contains("endif") {
                if !stack.isEmpty { _ = stack.removeLast() }
            }
        }
        guard let innermost = stack.last else {
            // Injection outside any conditional — always renders.
            return true
        }
        var defaultTrue = innermost.condition.contains("is undefined or")
            || innermost.condition.contains("is not false")
        if !defaultTrue, innermost.condition.contains("enable_thinking"),
           template.range(
              of: #"\{%-?\s*set\s+enable_thinking\s*=\s*true\s*-?%\}"#,
              options: .regularExpression) != nil
        {
            defaultTrue = true
        }
        return innermost.sawElse ? !defaultTrue : defaultTrue
    }

    private static func loadChatTemplate(modelDir: URL) -> String? {
        let tcPath = modelDir.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: tcPath),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let template = json["chat_template"] as? String {
            return template
        }
        let jinjaPath = modelDir.appendingPathComponent("chat_template.jinja")
        return try? String(contentsOf: jinjaPath, encoding: .utf8)
    }
}

/// Incremental text for the image VLM stream. One yielded token per id,
/// so `completion_tokens` matches the engine's generated-id count.
///
/// Uses `decode(tokenIds:)`, which this mlx-swift-lm tokenizer already has.
/// `StreamingDetokenizer` is not on that checkout.
final class VLMStreamDetokenizer: @unchecked Sendable {
    private let decode: ([Int]) -> String
    private var ids: [Int] = []
    private var shown = ""

    init(decode: @escaping ([Int]) -> String) {
        self.decode = decode
    }

    func push(_ token: Int) -> String {
        ids.append(token)
        let full = decode(ids)
        let delta: String
        if full.hasPrefix(shown) {
            delta = String(full.dropFirst(shown.count))
        } else {
            delta = full
        }
        shown = full
        return delta
    }
}

public struct Tokenizer: Sendable {
    public let encode: @Sendable (String) -> [Int]
    public let decode: @Sendable ([Int]) -> String
    /// Raw ByteLevel piece for an id (e.g. `"å¨"`), when the underlying
    /// tokenizer exposes it. `ByteLevelUTF8Guard` reconstructs token bytes
    /// from these; nil leaves the UTF-8 constraint off.
    public let convertIdToToken: (@Sendable (Int) -> String?)?
    public let eosToken: String?
    public let eosTokenId: Int?

    public init(
        encode: @Sendable @escaping (String) -> [Int],
        decode: @Sendable @escaping ([Int]) -> String,
        eosToken: String?,
        eosTokenId: Int?,
        convertIdToToken: (@Sendable (Int) -> String?)? = nil
    ) {
        self.encode = encode
        self.decode = decode
        self.eosToken = eosToken
        self.eosTokenId = eosTokenId
        self.convertIdToToken = convertIdToToken
    }
}

/// Owns a finished VLM generation's pages and KV cache.
///
/// Destroying those objects syncs the GPU. Doing that on a second thread
/// while `tokenizer.decode` still runs deadlocks after the Prefill log, so
/// the worker never writes the result line and the host stays blocked in
/// `read`. Stash the objects, return the text, write stdout, then drain.
private final class VLMWorkingSetRetirement: @unchecked Sendable {
    var caches: [KVCache]
    var boxed: [KVCache]?
    var imageInput: LMInput

    init(caches: [KVCache], boxed: [KVCache]?, imageInput: LMInput) {
        self.caches = caches
        self.boxed = boxed
        self.imageInput = imageInput
    }

    fileprivate func release() {
        caches = []
        boxed = nil
        imageInput = LMInput(tokens: MLXArray([Int32(0)]))
        MLXMemoryGate.clearCache()
    }
}

private enum VLMDeferredRelease {
    private static let lock = NSLock()
    // StrictConcurrency: lock-guarded static (same pattern as UnlimitedOCRLayerKernel / FlintM4MaxPrefill).
    private nonisolated(unsafe) static var pending: [VLMWorkingSetRetirement] = []

    static func stash(_ item: VLMWorkingSetRetirement) {
        lock.lock()
        pending.append(item)
        lock.unlock()
    }

    static func drain() {
        lock.lock()
        let items = pending
        pending.removeAll()
        lock.unlock()
        for item in items {
            item.release()
        }
    }
}

public final class MLXEngine: InferenceEngineProtocol, @unchecked Sendable {
    public private(set) var isReady: Bool

    public let pool: EnginePool
    public let metricsStore: MetricsStore
    public let sessionManager: ChatSessionManager
    public let turboQuantService: TurboQuantService
    public let adapterService: AdapterService
    public let specDecoder: SpeculativeDecoder
    public let fusedBatchDecoder: FusedBatchDecoder
    public let budgetTracker: MemoryBudgetTracker
    public let memoryEnforcer: ProcessMemoryEnforcer?
    public lazy var batchScheduler = BatchScheduler(engine: self)
    public var settingsProvider: (@Sendable (String) -> ModelSettings?)?
    private var prefixCacheManagers: [String: PrefixCacheManager]
    /// Operational kill switch mirrored from `ServerConfig.prefixCacheEnabled`.
    /// Read inside `lock.withLock` from `getOrCreatePrefixCacheManager`. Default
    /// `true` matches the historical behavior; engine sync from configuration
    /// happens via `setPrefixCacheEnabled(_:)`.
    private var prefixCacheEnabled: Bool = true
    /// In-memory override for the long-term prefix store. Nil fields fall
    /// through to `NOVA_PREFIX_CACHE_*` and `~/.config/novamlx/prefix-cache-*`.
    private var prefixCacheExplicit = PrefixCacheLocation.Persisted()
    /// Per-model cache of `TokenMaskBuilder` instances. Built on first
    /// structured-output request; invalidated on model unload. Avoids the
    /// per-request cost of decoding every token in the vocabulary (250k+
    /// tokens for Qwen3.6 / Gemma-4).
    public let tokenMaskBuilderCache = TokenMaskBuilderCache()
    /// Per-model cache of `ByteLevelTokenBytes` (Flint UTF-8 continuation
    /// masks). Built on first Flint request; one vocabulary scan per model.
    public let byteLevelTokenBytesCache = ByteLevelTokenBytesCache()
    private var activeCount: Int
    private var activeTasks: [UUID: Task<Void, Never>]
    private let lock = NovaMLXLock()

    private var totalRequests: UInt64
    private var totalTokensGenerated: UInt64
    private var totalInferenceTime: TimeInterval

    private var deferredClearCounter: Int = 0
    private let deferredClearThreshold: Int = 2
    private let wiredPolicy = MLXLMCommon.WiredSumPolicy()

    public init(kvCacheCapacity: Int = 1024, maxMemoryMB: UInt64 = 2048, maxConcurrent: Int = 8, metricsStore: MetricsStore? = nil, maxProcessMemory: String = "auto") {
        // Safety net: physMem - 2GB for MLX allocator. Our ProcessMemoryEnforcer
        // runs at a lower soft limit and evicts proactively. This is only hit
        // if our enforcement layer fails.
        let physMem = ProcessInfo.processInfo.physicalMemory
        let safetyReserve: UInt64 = 2 * 1024 * 1024 * 1024
        let mlxLimitBytes = physMem > safetyReserve ? physMem - safetyReserve : physMem / 2
        MLX.Memory.memoryLimit = Int(mlxLimitBytes)
        MLX.Memory.cacheLimit = ResourceLimits.cacheLimitBytes(gpuLimit: mlxLimitBytes, autoExclusive: true)

        self.isReady = false
        self.pool = EnginePool(maxMemoryMB: maxMemoryMB)
        self.metricsStore = metricsStore ?? MetricsStore(baseDirectory: NovaMLXPaths.baseDir)
        self.sessionManager = ChatSessionManager()
        self.turboQuantService = TurboQuantService()
        self.adapterService = AdapterService()
        self.specDecoder = SpeculativeDecoder()
        self.fusedBatchDecoder = FusedBatchDecoder()
        self.budgetTracker = MemoryBudgetTracker(gpuLimitBytes: mlxLimitBytes)

        // ProcessMemoryEnforcer — configurable soft/hard limit with 1s polling
        let limit = ProcessMemoryLimit.parse(maxProcessMemory)
        self.memoryEnforcer = ProcessMemoryEnforcer(
            pool: pool,
            settingsProvider: nil, // set later via configureSettingsProvider
            limit: limit,
            physicalRAM: physMem
        )

        self.prefixCacheManagers = [:]
        self.activeCount = 0
        self.activeTasks = [:]
        self.totalRequests = 0
        self.totalTokensGenerated = 0
        self.totalInferenceTime = 0
        FusedSDPARegistration.register()
        NovaMLXLog.info("[Engine] MLX Engine initialized (maxMemory: \(maxMemoryMB)MB, mlxLimit: \(mlxLimitBytes / 1024 / 1024)MB)")
    }

    static let tokenizerLoader = LocalTokenizerLoader()

    /// Ensure the model directory has a usable chat template, and that
    /// `tokenizer_config.json.chat_template` (canonical per HuggingFace) and any
    /// standalone `chat_template.jinja` are consistent.
    ///
    /// Background — swift-transformers (Hub.swift) prefers `chat_template.jinja`
    /// over `tokenizer_config.json.chat_template` when both exist; the .jinja
    /// content silently overwrites the config field. If the .jinja is stale or
    /// from a different family, the model is prompted in the wrong format and
    /// emits tokens that look like control-token leakage and turn-impersonation
    /// hallucination but are actually faithful continuation of the wrong format.
    ///
    /// Behavior here:
    ///   • If `ChatTemplateLibrary` has a maintained template for this model,
    ///     write it into `tokenizer_config.json.chat_template` AND remove any
    ///     stale `chat_template.jinja` so swift-transformers doesn't override it.
    ///   • If both `tokenizer_config.json.chat_template` and `chat_template.jinja`
    ///     exist but disagree, log a WARN and quarantine the .jinja file
    ///     (renamed `.jinja.disagreed-with-tokenizer_config`) — the canonical
    ///     `tokenizer_config.json` value wins.
    ///   • If neither source has a usable template, log a clear error. We
    ///     intentionally do NOT inject a generic fallback — guessing a chat
    ///     format for an arbitrary model corrupts inference more often than not.
    /// Where the tokenizer (and so the chat template) actually lives: official Qwen4
    /// checkpoints keep the HF tokenizer under `tokenizer-compat/` (LocalTokenizerLoader).
    static func tokenizerDirectory(for modelDir: URL) -> URL {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: modelDir.appendingPathComponent("tokenizer.json").path) else {
            return modelDir
        }
        let compat = modelDir.appendingPathComponent("tokenizer-compat")
        return fm.fileExists(atPath: compat.appendingPathComponent("tokenizer.json").path) ? compat : modelDir
    }

    static func ensureChatTemplate(modelDir: URL, modelId: String, family: ModelFamily, architecture: String? = nil) {
        let fm = FileManager.default
        if family == .flint {
            _ = FlintRecChatTemplate.install(modelDir: modelDir, modelId: modelId)
            return
        }

        let tcPath = modelDir.appendingPathComponent("tokenizer_config.json")
        let jinjaPath = modelDir.appendingPathComponent("chat_template.jinja")
        let jsonPath = modelDir.appendingPathComponent("chat_template.json")
        let backupPath = modelDir.appendingPathComponent("chat_template.jinja.disabled-by-novamlx")

        // One-shot cleanup notice — if we have a pre-existing quarantine backup
        // and the current config is healthy (tokenizer_config.json has a
        // non-empty template, no live .jinja conflict), log a single info line
        // suggesting the user can delete the backup. We don't auto-delete:
        // the backup may be the user's only record of what the corrupt
        // template looked like.
        if fm.fileExists(atPath: backupPath.path) && !fm.fileExists(atPath: jinjaPath.path) {
            if let data = try? Data(contentsOf: tcPath),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let t = json["chat_template"] as? String, !t.isEmpty {
                NovaMLXLog.info("[ChatTemplate] \(modelId): pre-existing quarantine backup at \(backupPath.lastPathComponent); current tokenizer_config.json template (\(t.count) chars) is being used. The backup can be safely deleted if you no longer need it for inspection.")
            }
        }

        // 1. Read whatever templates currently exist on disk.
        let configTemplate = readConfigChatTemplate(at: tcPath)
        let jinjaTemplate: String? = fm.fileExists(atPath: jinjaPath.path)
            ? (try? String(contentsOf: jinjaPath, encoding: .utf8)).flatMap { $0.isEmpty ? nil : $0 }
            : nil

        // GLM Jinja uses attribute indexes (`m.content.0.type`). swift-jinja
        // rejects that as "Expected identifier but found number." Rewrite to
        // `m.content[0].type` and keep the .jinja from overriding it.
        if family == .glm {
            let baseline = configTemplate ?? jinjaTemplate
            let chosen = ChatTemplateLibrary.resolve(
                modelId: modelId,
                family: family,
                architecture: architecture,
                downloadedTemplate: baseline
            ) ?? baseline
            if let chosen {
                let (fixed, rewrites) = GlmJinja.rewriteNumericIndexes(chosen)
                if fixed != configTemplate {
                    injectTemplate(fixed, into: modelDir, modelId: modelId)
                }
                if rewrites > 0 {
                    NovaMLXLog.info(
                        "[ChatTemplate] \(modelId): swift-jinja numeric index rewrite \(rewrites) (.N → [N])"
                    )
                }
                quarantineJinjaIfPresent(
                    jinjaPath: jinjaPath,
                    reason: "glm swift-jinja index rewrite",
                    modelId: modelId
                )
                return
            }
        }

        // 2. Apply NovaMLX-maintained override if ChatTemplateLibrary has one.
        //    The override is the source of truth: write it to tokenizer_config and
        //    remove any .jinja file (which swift-transformers would otherwise prefer).
        let baselineForResolve = configTemplate ?? jinjaTemplate
        if let resolved = ChatTemplateLibrary.resolve(
            modelId: modelId,
            family: family,
            architecture: architecture,
            downloadedTemplate: baselineForResolve
        ) {
            if resolved != configTemplate {
                injectTemplate(resolved, into: modelDir, modelId: modelId)
            }
            quarantineJinjaIfPresent(jinjaPath: jinjaPath, reason: "NovaMLX override applied", modelId: modelId)
            return
        }

        // 3. No NovaMLX override — reconcile what's already on disk.
        switch (configTemplate, jinjaTemplate) {
        case let (.some(cfg), .some(jinja)) where cfg != jinja:
            // Disagreement. tokenizer_config.json is canonical per HF spec.
            // Quarantine the .jinja so swift-transformers stops overriding.
            NovaMLXLog.warning("[ChatTemplate] \(modelId): tokenizer_config.json.chat_template (\(cfg.count) chars) and chat_template.jinja (\(jinja.count) chars) DISAGREE — keeping config, quarantining .jinja (swift-transformers would otherwise prefer the .jinja file)")
            quarantineJinjaIfPresent(jinjaPath: jinjaPath, reason: "disagreed-with-tokenizer_config", modelId: modelId)

        case (.none, .some(let jinja)):
            // Promote .jinja content into tokenizer_config.json so it's the canonical source,
            // then remove the .jinja file so future updates don't drift.
            promoteJinjaToConfig(jinjaContent: jinja, tcPath: tcPath, modelId: modelId)
            quarantineJinjaIfPresent(jinjaPath: jinjaPath, reason: "promoted-to-tokenizer_config", modelId: modelId)

        case (.some, _):
            // tokenizer_config has a valid template; ensure no stale .jinja overrides it.
            if let jinja = jinjaTemplate, jinja == configTemplate {
                // Identical content — fine, no action.
                _ = jinja
            }

        case (.none, .none):
            // Last resort: chat_template.json (rare).
            if fm.fileExists(atPath: jsonPath.path) {
                NovaMLXLog.info("[ChatTemplate] \(modelId): using chat_template.json (no tokenizer_config.json template)")
                return
            }
            // Unlimited OCR's processor builds the prompt itself. The official
            // pack often ships no jinja; an identity template keeps load quiet
            // and lets a chat request reach that processor.
            if UnlimitedOCRGeneration.preservesLayoutTags(modelId: modelId, architecture: architecture) {
                let identity = "{% for message in messages %}{{ message['content'] }}{% endfor %}"
                injectTemplate(identity, into: modelDir, modelId: modelId)
                return
            }
            // No usable template anywhere. Do NOT inject a guessed fallback.
            NovaMLXLog.error("[ChatTemplate] \(modelId): no chat template found in tokenizer_config.json, chat_template.jinja, or chat_template.json — chat requests will fail. Re-download the model or supply a maintained template via ChatTemplateLibrary.")
        }
    }

    /// Read `chat_template` from `tokenizer_config.json` if present and non-empty.
    private static func readConfigChatTemplate(at tcPath: URL) -> String? {
        guard let data = try? Data(contentsOf: tcPath),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        if let str = json["chat_template"] as? String, !str.isEmpty { return str }
        // Some configs use an array form: [{"name": "default", "template": "..."}]
        if let arr = json["chat_template"] as? [[String: Any]] {
            for entry in arr {
                if entry["name"] as? String == "default", let t = entry["template"] as? String, !t.isEmpty {
                    return t
                }
            }
        }
        return nil
    }

    /// Inject a resolved template into tokenizer_config.json so the tokenizer picks it up.
    private static func injectTemplate(_ template: String, into modelDir: URL, modelId: String) {
        let tcPath = modelDir.appendingPathComponent("tokenizer_config.json")
        guard let data = try? Data(contentsOf: tcPath),
              var json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            NovaMLXLog.warning("[ChatTemplate] \(modelId): no tokenizer_config.json to inject into")
            return
        }
        json["chat_template"] = template
        guard let newData = try? JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]) else { return }
        do {
            try newData.write(to: tcPath, options: .atomic)
            NovaMLXLog.info("[ChatTemplate] \(modelId): wrote maintained template to tokenizer_config.json (\(template.count) chars)")
        } catch {
            NovaMLXLog.warning("[ChatTemplate] \(modelId): failed to write tokenizer_config.json: \(error)")
        }
    }

    /// Move a chat_template.jinja file out of the way so swift-transformers
    /// stops loading it. The file is renamed (not deleted) so the user can
    /// inspect or restore it manually if needed.
    private static func quarantineJinjaIfPresent(jinjaPath: URL, reason: String, modelId: String) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: jinjaPath.path) else { return }
        let backup = jinjaPath.appendingPathExtension("disabled-by-novamlx")
        // If a previous quarantine file exists, leave it alone — never overwrite.
        guard !fm.fileExists(atPath: backup.path) else {
            // Quietly remove the live .jinja since we already have a backup; future
            // model updates would otherwise re-trigger the same cycle.
            try? fm.removeItem(at: jinjaPath)
            NovaMLXLog.info("[ChatTemplate] \(modelId): removed chat_template.jinja (existing backup at \(backup.lastPathComponent), reason=\(reason))")
            return
        }
        do {
            try fm.moveItem(at: jinjaPath, to: backup)
            NovaMLXLog.info("[ChatTemplate] \(modelId): quarantined chat_template.jinja → \(backup.lastPathComponent) (reason=\(reason))")
        } catch {
            NovaMLXLog.warning("[ChatTemplate] \(modelId): failed to quarantine chat_template.jinja: \(error)")
        }
    }

    /// Copy chat_template.jinja content into tokenizer_config.json's
    /// `chat_template` field so it becomes the canonical (HF-compliant) source.
    private static func promoteJinjaToConfig(jinjaContent: String, tcPath: URL, modelId: String) {
        guard let data = try? Data(contentsOf: tcPath),
              var json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            // No tokenizer_config.json — create one carrying just the template.
            let minimal: [String: Any] = ["chat_template": jinjaContent]
            if let newData = try? JSONSerialization.data(withJSONObject: minimal, options: [.prettyPrinted, .sortedKeys]) {
                try? newData.write(to: tcPath, options: .atomic)
                NovaMLXLog.info("[ChatTemplate] \(modelId): created tokenizer_config.json with template promoted from .jinja (\(jinjaContent.count) chars)")
            }
            return
        }
        json["chat_template"] = jinjaContent
        if let newData = try? JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]) {
            do {
                try newData.write(to: tcPath, options: .atomic)
                NovaMLXLog.info("[ChatTemplate] \(modelId): promoted chat_template.jinja into tokenizer_config.json (\(jinjaContent.count) chars)")
            } catch {
                NovaMLXLog.warning("[ChatTemplate] \(modelId): failed to promote .jinja into tokenizer_config.json: \(error)")
            }
        }
    }

    public func loadModel(from url: URL, config: ModelConfig, progress: (@Sendable (LoadPhase) -> Void)? = nil, skipMemoryGate: Bool = false) async throws -> ModelContainer {
        await CustomModelRegistration.ensureRegistered()
        let container = ModelContainer(identifier: config.identifier, config: config)
        NovaMLXLog.info("[Engine] Loading model from: \(url.path)")

        if NovaMLXUtils.hasGGUFWeights(in: url) {
            do {
                try NovaMLXUtils.prepareGGUFModelDirectory(url)
                NovaMLXLog.info("[Engine] Prepared GGUF sidecars (config/tokenizer) for \(config.identifier.id)")
            } catch {
                throw NovaMLXError.modelLoadFailed(config.identifier.id, underlying: error)
            }
        }

        // Ensure chat template exists — models without it will crash on inference.
        // Check tokenizer_config.json, chat_template.jinja, chat_template.json in order.
        let configJson = (try? Data(contentsOf: url.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        let arch = (configJson?["architectures"] as? [String])?.first
        if !NovaMLXEngine.isDFlashDraftConfig(at: url) {
            Self.ensureChatTemplate(modelDir: Self.tokenizerDirectory(for: url), modelId: config.identifier.id, family: config.identifier.family, architecture: arch)
        }

        // --- Pre-load memory gate ---
        progress?(.feasibilityChecking)
        // Distributed inference Workers may intentionally exceed the recommended working set
        // since they only use a subset of layers. Skip the gate when explicitly requested.
        if !skipMemoryGate {
        if let configJson, Glm5NextMemory.isTextModel(configJson) {
            let weightBytes = Glm5NextMemory.indexedWeightBytes(at: url)
                ?? Self.estimateModelWeightSize(at: url)
                ?? 0
            if let message = Glm5NextMemory.refusalMessage(
                modelId: config.identifier.id,
                weightBytes: weightBytes,
                physicalBytes: ProcessInfo.processInfo.physicalMemory
            ) {
                NovaMLXLog.error("[MemoryGate] \(message)")
                throw NovaMLXError.configurationError(message)
            }
        }
        if let configJson, NemotronHPuzzleMemory.isTextPuzzle(configJson) {
            if let vision = configJson["vision_config"], !(vision is NSNull) {
                throw NovaMLXError.configurationError(
                    """
                    \(config.identifier.id) includes vision_config. This build loads \
                    Nemotron 3.5 Bolt as text only. Use a Rapid-MLX text quant \
                    (4-bit or 3-bit). Image and video inputs are not supported.
                    """
                )
            }
            let weightBytes = NemotronHPuzzleMemory.indexedWeightBytes(at: url)
                ?? Self.estimateModelWeightSize(at: url)
                ?? 0
            if let message = NemotronHPuzzleMemory.refusalMessage(
                modelId: config.identifier.id,
                weightBytes: weightBytes,
                physicalBytes: ProcessInfo.processInfo.physicalMemory
            ) {
                NovaMLXLog.error("[MemoryGate] \(message)")
                throw NovaMLXError.configurationError(message)
            }
        }
        // Check ProcessMemoryEnforcer soft limit BEFORE loading weights.
        // If we can't fit the new model under the soft limit, evict LRU unpinned
        // models to make room. If that's not enough, fail fast with a clear error
        // instead of loading weights and immediately triggering enforcer eviction.
        if let enforcer = memoryEnforcer {
            let enforcerStatus = await enforcer.status
            if enforcerStatus.enabled && enforcerStatus.softLimitBytes > 0 {
                if let estimatedBytes = Self.estimateModelWeightSize(at: url) {
                    // Peak memory during eval(): model weights + Metal buffer materialization.
                    // Staged eval (for models >30GB) keeps peak to ~model_size + one batch.
                    // Without staged eval, peak can reach ~1.3x.
                    let safetyMargin = MemoryFeasibility.evaluateSafetyMargin(estimatedBytes: estimatedBytes)
                    let neededBytes = estimatedBytes + safetyMargin

                    // Also check against Metal's recommended working set size.
                    // If peak would exceed it, fail fast with a clear message.
                    if let maxGPU = MLX.GPU.maxRecommendedWorkingSetBytes(), maxGPU > 0,
                       neededBytes > UInt64(maxGPU) {
                        let neededMB = neededBytes / 1_048_576
                        let maxMB = UInt64(maxGPU) / 1_048_576
                        NovaMLXLog.error("[MemoryGate] Model peak (\(neededMB)MB) exceeds Metal working set (\(maxMB)MB) for \(config.identifier.displayName)")
                        throw NovaMLXError.insufficientMemory(neededMB: neededMB, availableMB: maxMB, modelId: config.identifier.displayName)
                    }

                    let currentBytes = UInt64(MLX.Memory.activeMemory)
                    if currentBytes + neededBytes > enforcerStatus.softLimitBytes {
                        NovaMLXLog.info("[MemoryGate] Need \(neededBytes / 1_048_576)MB, have \(currentBytes / 1_048_576)MB free of \(enforcerStatus.softLimitBytes / 1_048_576)MB limit — attempting LRU eviction")
                        progress?(.evicting)
                        let ok = await ensureMemoryHeadroom(neededBytes: neededBytes, softLimitBytes: enforcerStatus.softLimitBytes)
                        if !ok {
                            let afterCurrent = UInt64(MLX.Memory.activeMemory)
                            let availableMB = enforcerStatus.softLimitBytes > afterCurrent ? (enforcerStatus.softLimitBytes - afterCurrent) / 1_048_576 : 0
                            let neededMB = neededBytes / 1_048_576
                            NovaMLXLog.error("[MemoryGate] Insufficient memory for \(config.identifier.displayName): need \(neededMB)MB, available \(availableMB)MB")
                            throw NovaMLXError.insufficientMemory(neededMB: neededMB, availableMB: availableMB, modelId: config.identifier.displayName)
                        }
                        NovaMLXLog.info("[MemoryGate] Headroom secured after LRU eviction")
                    }
                }
            }
        }
        } // end if !skipMemoryGate
        // --- End pre-load memory gate ---

        // Acquire the wired reservation BEFORE the weights materialize. Safetensors
        // arrays allocate their buffers when first evaluated (during loadContainer /
        // warm-up); MLX wires allocations made while the wired limit is elevated.
        // Acquiring it after load (as before) left the weights in pageable memory:
        // under pressure from other processes the OS evicted them and the first
        // request after idle re-read the whole pack from SSD (a 73 GB Ling pack took
        // ~145 s, timing out clients). The post-load block below reconciles the size.
        var preLoadWiredTicket: WiredMemoryTicket?
        if !TierManifestLoader.isTiered(url) {
            let estBytes = Self.estimateModelWeightSize(at: url).map { Int($0) } ?? 0
            let alreadyReserved = pool.reservedWiredBytes
            let availableMem = Self.getAvailablePhysicalMemory()
            let recommended = GPU.maxRecommendedWorkingSetBytes().map { Int($0) }
            if estBytes > 0 {
                switch WiredReservationPlanner.decide(
                    thisModelBytes: estBytes,
                    alreadyReservedBytes: alreadyReserved,
                    availablePhysicalBytes: availableMem,
                    recommendedWorkingSetBytes: recommended
                ) {
                case .reserve(let bytes):
                    let ticket = wiredPolicy.ticket(size: bytes, kind: MLX.WiredMemoryTicketKind.reservation)
                    if await Self.startWiredReservation(ticket) {
                        preLoadWiredTicket = ticket
                        NovaMLXLog.info(
                            "[Engine] Wired reservation acquired pre-load: \(bytes / 1_048_576)MB for \(config.identifier.displayName) (weights will allocate wired)"
                        )
                    } else {
                        _ = await ticket.end()
                    }
                case .skip:
                    break
                }
            }
        }

        progress?(.loadingWeights)
        let activeBeforeLoad = MLX.Memory.activeMemory

        // VLM models must be loaded via VLMModelFactory — they need vision tower
        // and VLM-specific prepare()/callAsFunction implementations.
        // Audio/image models should never reach this path — they are routed to
        // specialized services by InferenceService.loadModel() before getting here.
        let isVLM = config.modelType == .vlm
        if config.modelType == .audio {
            throw NovaMLXError.apiError("Audio models should be loaded via TranscriptionService, not MLXEngine. Model: \(config.identifier.id)")
        }
        if config.modelType == .image {
            throw NovaMLXError.apiError("Image models should be loaded via ImageGenerationService, not MLXEngine. Model: \(config.identifier.id)")
        }
        let mlxContainer: MLXLMCommon.ModelContainer
        do {
            if isVLM {
                mlxContainer = try await VLMModelFactory.shared.loadContainer(
                    from: url,
                    using: Self.tokenizerLoader
                )
            } else {
                mlxContainer = try await LLMModelFactory.shared.loadContainer(
                    from: url,
                    using: Self.tokenizerLoader
                )
            }
        } catch {
            if let ticket = preLoadWiredTicket { _ = await ticket.end() }
            throw error
        }

        let mlxTokenizer = await mlxContainer.tokenizer
        let eosString = mlxTokenizer.eosToken
        let tokenizer = Tokenizer(
            encode: { text in mlxTokenizer.encode(text: text) },
            decode: { tokens in
                let result = mlxTokenizer.decode(tokenIds: tokens)
                // Fallback for special tokens (e.g. <think) that decode may skip:
                // if single-token decode returns empty, look up the token text directly
                if result.isEmpty && tokens.count == 1,
                   let tokenText = mlxTokenizer.convertIdToToken(tokens[0]) {
                    return tokenText
                }
                return result
            },
            eosToken: eosString,
            eosTokenId: mlxTokenizer.eosTokenId,
            convertIdToToken: { id in mlxTokenizer.convertIdToToken(id) }
        )

        container.setLoaded(mlxContainer: mlxContainer, tokenizer: tokenizer)

        progress?(.warmingUp)

        let decodeInfo = await mlxContainer.perform { (context: ModelContext) -> SendableBox<(Int, Int, Bool, Bool)> in
            // loadWeights already called prepare() except TIE, which now also prepares.
            // Re-run is cheap/idempotent for fused GDN; required if a loader skipped it.
            try? context.model.prepare()
            let compiled = (context.model as? any CompiledDecodeReporting)?.compiledDecodeSegmentCount ?? 0
            let mtpLen = Self.mtpHeadBlock(context.model)
            let nativeMtp = Self.isMtpTargetModel(context.model) && mtpLen >= 2
            let optIn = nativeMtp && Qwen4MtpRouting.isQwen4(context.model)
            return SendableBox((compiled, mtpLen, nativeMtp, optIn))
        }
        container.compiledDecodeSegmentCount = decodeInfo.value.0
        container.hasNativeMtp = decodeInfo.value.2
        container.nativeMtpOptIn = decodeInfo.value.3
        NovaMLXLog.info(
            "[Engine] decode path \(config.identifier.id): compiledSegments=\(decodeInfo.value.0) nativeMtpHead=\(decodeInfo.value.2) optIn=\(decodeInfo.value.3) mtpBlock=\(decodeInfo.value.1) nativeMtpVerify=opt-in (Ling, Qwen4)"
        )

        // Warm the weights and kernels so the first request does not pay for it.
        // Safetensors weights are mmapped and only read when first evaluated: on
        // Ling-3.2-air the first request paged 68 GB in from the SSD and compiled
        // every kernel (35 s TTFT for a 2K prompt); warm requests take 3-5 s. One
        // short prefill and one decode step touch every layer and trace the compiled
        // decode segments. Skipped for VLMs (they need prepare(input:)), for
        // tiered/streamed models (a warm-up would pull every shard in), and with
        // NOVAMLX_SKIP_WARMUP=1.
        // Also skipped for a TIE (tier-manifest.json) model: its shard modules hold
        // an unevaluated random quantized init until the hooks fill them from
        // the shards, and a forward would materialize tens of GB of it.
        if container.config.modelType != .vlm,
           ProcessInfo.processInfo.environment["NOVAMLX_SKIP_WARMUP"] == nil,
           !TierManifestLoader.isTiered(url),
           TierHooks.linearHook == nil, TierHooks.switchLinearHook == nil,
           TierHooks.linearSyncHook == nil, TierHooks.switchLinearSyncHook == nil
        {
            let warmupStart = Date()
            // Runs on the MLX executor thread: the compiled decode segments trace
            // there during generation, so tracing them here on the same thread keeps
            // them on the thread generation uses (the compile cache itself is
            // process-global, see Scripts/patch-mlx-compile-cache.swift).
            await mlxContainer.perform { (context: ModelContext) in
                do {
                    let model = context.model
                    container.compiledDecodeReleaser = { (model as? any CompiledDecodeReporting)?.releaseCompiledDecode() }
                    var cache: [KVCache]? = try model.newCache(parameters: nil)
                    let traceWarmup = CompiledDecodeSegmentCache.traceReleaseEnabled
                    // NOVAMLX_TRACE_RELEASE=1: the warm-up must not leave its own arrays
                    // behind — active memory has to return to the pre-warm-up value once
                    // its cache and logits are gone (measured on the MLX thread).
                    var warmupBefore = 0
                    var warmupAfterPrefill = 0
                    var warmupAfterDecode = 0
                    MLXGPUExecutor.shared.sync {
                        warmupBefore = traceWarmup ? Memory.activeMemory : 0
                        var out = model(
                            MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)]).reshaped(1, 4), cache: cache)
                        eval(out)
                        warmupAfterPrefill = traceWarmup ? Memory.activeMemory : 0
                        out = model(MLXArray([Int32(5)]).reshaped(1, 1), cache: cache)
                        eval(out)
                        warmupAfterDecode = traceWarmup ? Memory.activeMemory : 0
                        out = MLXArray()
                    }
                    cache = nil
                    if traceWarmup {
                        MLXGPUExecutor.shared.sync {
                            let afterDrop = Memory.activeMemory
                            NovaMLXLog.info(
                                "[ReleaseTrace] warm-up \(config.identifier.id): active before \(warmupBefore / 1_048_576)MB → after prefill \(warmupAfterPrefill / 1_048_576)MB → after decode \(warmupAfterDecode / 1_048_576)MB → cache and logits dropped \(afterDrop / 1_048_576)MB (Δ vs before \((afterDrop - warmupBefore) / 1_048_576)MB)"
                            )
                        }
                    }
                    NovaMLXLog.info(
                        "[Engine] warm-up for \(config.identifier.id): weights paged in and kernels compiled in \(String(format: "%.1f", Date().timeIntervalSince(warmupStart)))s"
                    )
                    // DFlash2 targets: run one short speculative generation so the
                    // drafter weights page in and the verify / drafter kernels
                    // compile now, not on the first request (+130 ms draft there).
                    if ProcessInfo.processInfo.environment["NOVAMLX_SKIP_DFLASH_WARMUP"] == nil,
                       let draftId = NovaMLXEngine.dflashDraftCandidates(forMainId: config.identifier.id)
                           .first(where: { dflashCompanionReady(modelId: $0) })
                    {
                        let t0 = Date()
                        MLXGPUExecutor.shared.sync {
                            let params = GenerateParameters(maxTokens: 24, temperature: 0)
                            let input = LMInput(tokens: MLXArray((0 ..< 24).map { Int32(1000 + $0) }))
                            if var it = try? openDFlashIterator(
                                model: model, draftModelId: draftId, input: input, cache: nil,
                                parameters: params, processor: nil, promptTokenCount: 24,
                                logTag: "WARMUP")
                            {
                                while it.next() != nil {}
                            }
                        }
                        NovaMLXLog.info(
                            "[Engine] DFlash2 warm-up for \(config.identifier.id) with \(draftId) in \(String(format: "%.2f", Date().timeIntervalSince(t0)))s"
                        )
                    }
                } catch {
                    NovaMLXLog.warning("[Engine] warm-up skipped for \(config.identifier.id): \(error.localizedDescription)")
                }
            }
        }

        let model = await mlxContainer.perform { (context: ModelContext) in
            SendableBox(context.model)
        }

        // Read model architecture params from config.json.
        // We need head_dim for KV memory calculation and max_position_embeddings
        // for context window enforcement. Every HuggingFace model has these.
        var headDim = 128
        let configFile = url.appendingPathComponent("config.json")
        if let data = try? Data(contentsOf: configFile),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            // Multimodal models (Qwen3.5) store attention params in text_config
            let tc = (json["text_config"] as? [String: Any]) ?? json
            if let hd = tc["head_dim"] as? Int, hd > 0 {
                headDim = hd
            } else if let hs = tc["hidden_size"] as? Int,
                      let nah = tc["num_attention_heads"] as? Int, nah > 0 {
                headDim = hs / nah
            }

            // Auto-detect context length from max_position_embeddings.
            // This is the standard HuggingFace field that every LLM model defines.
            // Without this, all models default to 4096 which is wrong for most modern
            // models (Phi-3.5=128K, Qwen=128K, Llama-3=128K, etc).
            if let maxPos = tc["max_position_embeddings"] as? Int, maxPos > 0 {
                container.config.contextLength = maxPos
                NovaMLXLog.info("[Engine] Auto-detected context length: \(maxPos) tokens for \(config.identifier.displayName)")
            }

            let rootType = (json["model_type"] as? String)?.lowercased() ?? ""
            let textType = (tc["model_type"] as? String)?.lowercased() ?? ""
            if rootType == "glm5_next" || rootType == "glm5_next_text"
                || textType == "glm5_next_text"
            {
                if let rank = tc["kv_lora_rank"] as? Int, rank > 0 {
                    headDim = rank
                }
                let cap = Glm5NextMemory.validatedContextTokens
                if container.config.contextLength > cap {
                    NovaMLXLog.info(
                        "[Engine] GLM-5.3-Flash text path caps context at \(cap) tokens (checkpoint advertises \(container.config.contextLength))"
                    )
                    container.config.contextLength = cap
                }
                container.config.hasLinearAttention = true
                NovaMLXLog.info("[Engine] Detected glm5_next text model — will use ContinuousBatcher")
            }

            // Detect hybrid linear attention models (e.g. Qwen3.5, bailing_hybrid).
            // These use MambaCache/ArraysCache for linear_attention layers + KVCacheSimple for full_attention layers.
            // FusedBatchScheduler only supports KVCacheSimple, so these must use ContinuousBatcher.
            if let layerTypes = tc["layer_types"] as? [String],
               layerTypes.contains("linear_attention") {
                container.config.hasLinearAttention = true
                NovaMLXLog.info("[Engine] Detected hybrid linear attention model (\(layerTypes.filter { $0 == "linear_attention" }.count)/\(layerTypes.count) linear layers) — will use ContinuousBatcher")
            } else if let mt = tc["model_type"] as? String, mt == "bailing_hybrid" {
                container.config.hasLinearAttention = true
                NovaMLXLog.info("[Engine] Detected bailing_hybrid model (MLA+GLA) — will use ContinuousBatcher")
            } else if let mt = tc["model_type"] as? String,
                      mt == "nemotron_h_puzzle" || mt == "nemotron_h" {
                container.config.hasLinearAttention = true
                NovaMLXLog.info("[Engine] Detected \(mt) hybrid Mamba model — will use ContinuousBatcher")
            }
        }

        // Read generation_config.json — model author's recommended sampling params.
        // Priority: generation_config.json > per-family defaults > global ModelConfig defaults.
        var genConfig: GenerationConfig?
        let genConfigFile = url.appendingPathComponent("generation_config.json")
        if let data = try? Data(contentsOf: genConfigFile),
           let gen = try? JSONDecoder().decode(GenerationConfig.self, from: data) {
            genConfig = gen
            if let t = gen.temperature { container.config.temperature = t }
            if let p = gen.topP { container.config.topP = p }
            if let k = gen.topK { container.config.topK = k }
            if let r = gen.repetitionPenalty { container.config.repeatPenalty = r }
            if let f = gen.frequencyPenalty { container.config.frequencyPenalty = f }
            if let p = gen.presencePenalty { container.config.presencePenalty = p }
            if let m = gen.maxNewTokens { container.config.maxTokens = min(m, container.config.maxTokens) }
            NovaMLXLog.info("[Engine] generation_config.json: temp=\(gen.temperature?.description ?? "-"), topP=\(gen.topP?.description ?? "-"), topK=\(gen.topK?.description ?? "-")")
        }

        if config.identifier.family == .flint {
            let stops = FlintChatDecode.loadFinishStopIds(modelDirectory: url)
            container.setFlintFinishStopIds(stops)
            NovaMLXLog.info("[Flint] finish stops \(stops.sorted()) from checkpoint eos_token_id ∪ canonical role headers")
        }

        // Apply per-family sampling defaults for fields NOT set by generation_config.
        // frequencyPenalty/repetitionPenalty always come from family defaults since
        // generation_config.json rarely includes them.
        let familyOpt = ModelFamilyRegistry.shared.optimization(for: config.identifier.id, family: config.identifier.family)
        if let fs = familyOpt.samplingDefaults {
            if genConfig?.temperature == nil, let t = fs.temperature { container.config.temperature = t }
            if genConfig?.topP == nil, let p = fs.topP { container.config.topP = p }
            if genConfig?.topK == nil, let k = fs.topK { container.config.topK = k }
            if let m = fs.minP { container.config.minP = m }
            if genConfig?.frequencyPenalty == nil, let f = fs.frequencyPenalty { container.config.frequencyPenalty = f }
            if genConfig?.repetitionPenalty == nil, let r = fs.repetitionPenalty { container.config.repeatPenalty = r }
            if let m = fs.maxTokens { container.config.maxTokens = min(m, container.config.maxTokens) }
            if fs.frequencyPenalty != nil || fs.topK != nil {
                NovaMLXLog.info("[Engine] Family sampling defaults applied for \(config.identifier.family.rawValue): freqPenalty=\(fs.frequencyPenalty?.description ?? "-"), topK=\(fs.topK?.description ?? "-")")
            }
        }

        if let kvProvider = model.value as? KVCacheDimensionProvider, container.config.kvMemoryBytesPerToken == nil {
            let numLayers = kvProvider.kvHeads.count
            let kvHeadsSum = kvProvider.kvHeads.reduce(0, +)
            // KV cache per token = 2 (K+V) × sum(kvHeads per layer) × headDim × sizeof(Float16)
            let bytesPerToken = 2 * kvHeadsSum * headDim * MemoryLayout<Float16>.size
            container.config.kvMemoryBytesPerToken = bytesPerToken
            NovaMLXLog.info("[Engine] Auto-calculated KV memory: \(bytesPerToken / 1024)KB/token (\(numLayers) layers, \(kvHeadsSum) total kvHeads, headDim=\(headDim))")
        }

        let thisModelBytes = WiredReservationPlanner.thisModelWeightBytes(
            activeBefore: activeBeforeLoad,
            activeAfter: MLX.Memory.activeMemory,
            estimated: Self.estimateModelWeightSize(at: url)
        )
        let alreadyReserved = pool.reservedWiredBytes
        let availableMem = Self.getAvailablePhysicalMemory()
        let recommended = GPU.maxRecommendedWorkingSetBytes().map { Int($0) }
        NovaMLXLog.info(
            "[Engine] Wired reservation plan for \(config.identifier.displayName): thisModel=\(thisModelBytes / 1_048_576)MB alreadyReserved=\(alreadyReserved / 1_048_576)MB available=\(availableMem / 1_048_576)MB cap=\((recommended ?? 0) / 1_048_576)MB"
        )
        if let preLoad = preLoadWiredTicket {
            // Weights already allocated wired under the pre-load limit. Reconcile the
            // reservation to the measured size (top up if the estimate was low);
            // lowering the limit never unwires buffers that are already wired.
            var ticket = preLoad
            if thisModelBytes > preLoad.size {
                _ = await preLoad.end()
                let bigger = wiredPolicy.ticket(size: thisModelBytes, kind: MLX.WiredMemoryTicketKind.reservation)
                if await Self.startWiredReservation(bigger) {
                    ticket = bigger
                } else {
                    _ = await bigger.end()
                    ticket = preLoad
                    _ = await preLoad.start()
                }
            }
            container.setWiredReservation(ticket)
            NovaMLXLog.info(
                "[Engine] Wired memory reservation: \(ticket.size / 1_048_576)MB for \(config.identifier.displayName) (weights wired at load)"
            )
        } else {
            switch WiredReservationPlanner.decide(
                thisModelBytes: thisModelBytes,
                alreadyReservedBytes: alreadyReserved,
                availablePhysicalBytes: availableMem,
                recommendedWorkingSetBytes: recommended
            ) {
            case .skip(let reason):
                NovaMLXLog.warning(
                    "[Engine] Skipping wired reservation for \(config.identifier.displayName): \(reason). Weights are pageable; the first request after idle may re-read them from SSD."
                )
            case .reserve(let bytes):
                let reservationTicket = wiredPolicy.ticket(
                    size: bytes, kind: MLX.WiredMemoryTicketKind.reservation
                )
                let acquired = await Self.startWiredReservation(reservationTicket)
                if acquired {
                    container.setWiredReservation(reservationTicket)
                    NovaMLXLog.info(
                        "[Engine] Wired memory reservation: \(bytes / 1_048_576)MB for \(config.identifier.displayName) (post-load; weights may already be pageable)"
                    )
                } else {
                    _ = await reservationTicket.end()
                    NovaMLXLog.warning(
                        "[Engine] Skipping wired reservation for \(config.identifier.displayName): admission timed out. Weights are pageable."
                    )
                }
            }
        }

        // Chat-template sanity check — verify the rendering pipeline is healthy
        // before the model becomes serviceable. Failures here mean every chat
        // request will produce garbled output. We log warnings (not errors)
        // because some non-chat models (embeddings, base models) legitimately
        // have no chat template; the API layer will reject chat requests for
        // those models with a clear error message.
        await Self.runChatTemplateSanityCheck(
            mlxContainer: mlxContainer,
            modelId: config.identifier.id,
            modelType: config.modelType
        )

        // Optional upstream-fingerprint check (off by default; enable with
        // NOVAMLX_TEMPLATE_UPSTREAM_CHECK=1 env var). Compares the local
        // template (the one swift-transformers will actually render) against
        // the HuggingFace upstream copy. Result is cached for 24h.
        if config.modelType != .embedding {
            let templateForCheck: String = {
                let tcPath = url.appendingPathComponent("tokenizer_config.json")
                if let data = try? Data(contentsOf: tcPath),
                   let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                   let t = json["chat_template"] as? String, !t.isEmpty {
                    return t
                }
                let jinjaPath = url.appendingPathComponent("chat_template.jinja")
                return (try? String(contentsOf: jinjaPath, encoding: .utf8)) ?? ""
            }()
            if !templateForCheck.isEmpty {
                Task {
                    await ChatTemplateUpstreamCheck.shared.check(
                        modelId: config.identifier.id,
                        localTemplate: templateForCheck
                    )
                }
            }
        }

        // Auto-draft a test profile for this model if neither the bundled
        // registry nor the user has one. Writes to ~/.nova/profiles/_drafts/
        // for operator review. Skipped silently for embeddings (no chat).
        if config.modelType != .embedding {
            let registryHasOverride = ChatTemplateRegistry.shared.templateOverride(
                modelId: config.identifier.id,
                family: config.identifier.family,
                architecture: nil
            ) != nil
            ChatTemplateProfileDrafter.draftIfNeeded(
                modelId: config.identifier.id,
                modelDir: url,
                family: config.identifier.family,
                registryHasOverride: registryHasOverride
            )
        }

        pool.add(container)
        metricsStore.recordModelLoad()
        progress?(.ready)
        return container
    }

    /// Render a canonical test prompt through the loaded tokenizer and check the
    /// result for known failure modes:
    ///  • throws (no chat template, syntax error in Jinja)
    ///  • zero-length output (template silently produces empty string)
    ///  • unrendered Jinja (`{{`, `{%-` literals — template wasn't compiled)
    ///  • missing user content (the literal "ping_test_42" we injected isn't
    ///    represented in the rendered output → template loses user data)
    ///  • unbalanced common control tokens (`<|im_start|>` count != `<|im_end|>`,
    ///    `<start_of_turn>` != `<end_of_turn>`, etc.) — indicates a broken
    ///    template that opens turns it never closes.
    ///
    /// Each finding is logged with a stable `[ChatTemplateHealth]` prefix so
    /// operators can grep for it. This runs once per `loadModel`; the cost is
    /// negligible compared to weight loading.
    private static func runChatTemplateSanityCheck(
        mlxContainer: MLXLMCommon.ModelContainer,
        modelId: String,
        modelType: ModelType
    ) async {
        // Embedding-only models legitimately have no chat template. Skip.
        guard modelType != .embedding else { return }

        let tokenizer = await mlxContainer.tokenizer

        // Probe message designed to surface common bugs:
        // • Two roles to exercise turn separators.
        // • A unique sentinel string ("ping_test_42") that, after decode,
        //   should appear somewhere in the rendered output. If it doesn't,
        //   the template is dropping user content.
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "ping_test_42"]
        ]

        let renderedTokens: [Int]
        do {
            renderedTokens = try tokenizer.applyChatTemplate(
                messages: messages,
                tools: nil,
                additionalContext: nil
            )
        } catch {
            NovaMLXLog.warning("[ChatTemplateHealth] \(modelId): apply_chat_template threw — chat requests will fail (\(error.localizedDescription))")
            return
        }

        guard !renderedTokens.isEmpty else {
            NovaMLXLog.warning("[ChatTemplateHealth] \(modelId): chat template rendered to ZERO tokens — template is empty or filters out all input")
            return
        }

        let rendered = tokenizer.decode(tokenIds: renderedTokens, skipSpecialTokens: false)

        var issues: [String] = []

        // Unrendered Jinja → template body leaked into output (compile/runtime failure)
        for marker in ["{{", "}}", "{%-", "%}", "{#", "#}"] {
            if rendered.contains(marker) {
                issues.append("contains unrendered Jinja `\(marker)`")
                break
            }
        }

        // Sentinel preservation — without this, the model never sees user input
        if !rendered.contains("ping_test_42") {
            issues.append("user content sentinel missing from rendered output (template drops user.content)")
        }

        // Unbalanced common control-token pairs — heuristic, only flag if both >0 and counts differ
        let pairs: [(String, String)] = [
            ("<|im_start|>", "<|im_end|>"),
            ("<start_of_turn>", "<end_of_turn>"),
            ("<|start|>", "<|end|>"),
        ]
        for (open, close) in pairs {
            let openCount = rendered.components(separatedBy: open).count - 1
            let closeCount = rendered.components(separatedBy: close).count - 1
            // For some templates the assistant turn may legitimately leave the
            // last `<|im_start|>` open (waiting for completion), so we tolerate
            // openCount = closeCount + 1.
            if openCount > 0 || closeCount > 0 {
                if openCount > closeCount + 1 || closeCount > openCount {
                    issues.append("unbalanced \(open)/\(close): \(openCount) vs \(closeCount)")
                }
            }
        }

        // Cross-format leak: detect markers from a DIFFERENT family than the
        // primary one. E.g. a Qwen ChatML template that ALSO contains <|turn>
        // or <start_of_turn> is almost certainly corrupted.
        let detected = ChatTemplateFormat.detectAll(from: rendered)
        if detected.count > 1 {
            let formats = detected.map { "\($0.format) (\($0.confidence))" }.joined(separator: ", ")
            issues.append("multi-format markers in rendered output: \(formats) — likely template corruption (one family format expected)")
        }

        if issues.isEmpty {
            NovaMLXLog.info("[ChatTemplateHealth] \(modelId): rendering pipeline OK (\(renderedTokens.count) tokens, format=\(detected.first?.format.label ?? "unknown"))")
        } else {
            NovaMLXLog.warning("[ChatTemplateHealth] \(modelId): \(issues.count) issue(s) detected — \(issues.joined(separator: "; "))")
        }
    }

    // Memory recovery on Apple Silicon is synchronous, not a deferred VRAM problem:
    //  - pool.remove() drops array refs → ARC deallocates → MLX.Memory.activeMemory reflects freed bytes
    //  - MLX.Memory.clearCache() flushes the 512MB compute buffer cache immediately
    //  - ensureMemoryHeadroom() adds a 200ms settle per LRU eviction for Metal command buffer recycling
    //  - unified memory means no separate VRAM to recover; if activeMemory says it's free, it's free
    // Do NOT add a VRAM-recovery polling loop (a la Ollama's waitForVRAMRecovery) — that is a CUDA/ROCm
    // concern that does not apply to Apple Silicon. Verified 2026-05-06: back-to-back unload→load of
    // 20GB models succeeds without any explicit wait.
    public func unloadModel(_ identifier: ModelIdentifier) {
        // The GPU heartbeat holds the last decoded model; let it go first.
        GPUHeartbeat.shared.clearModel()
        if let container = pool.get(identifier.id),
           let ticket = container.wiredReservationTicket {
            Task { await ticket.end() }
            NovaMLXLog.info("[Engine] Wired memory reservation released for \(identifier.displayName)")
        }
        // Clear prefix cache for this model
        if let cacheManager = lock.withLock({ prefixCacheManagers.removeValue(forKey: identifier.id) }) {
            cacheManager.clear()
            NovaMLXLog.info("[PrefixCache] Prefix cache cleared for \(identifier.displayName)")
        }
        // Drop cached TokenMaskBuilder so its per-token vocabulary tables
        // (V × 3 arrays, 250k+ entries for Qwen3.6/Gemma-4) are released.
        let cacheRef = tokenMaskBuilderCache
        let modelIdForCache = identifier.id
        Task { await cacheRef.invalidate(modelId: modelIdForCache) }
        JSONGrammarMaskCache.tables.invalidate(modelId: modelIdForCache)
        SchemaGrammarMaskCache.tables.invalidate(modelId: modelIdForCache)
        CharacterGrammarMaskCache.tables.invalidate(modelId: modelIdForCache)
        _ = pool.remove(identifier.id)
        metricsStore.recordModelUnload()
        MLXMemoryGate.clearCache()
        NovaMLXLog.info(
            "[Engine] GPU cache cleared after unloading \(identifier.displayName): active \(MLXMemoryGate.activeBytes() / 1_048_576)MB, cache \(Memory.cacheMemory / 1_048_576)MB"
        )
        if CompiledDecodeSegmentCache.traceReleaseEnabled {
            releaseTrace("after pool.remove")
            // Ground truth for "did a compiled trace outlive its segment": drop
            // every entry of MLX's compile cache and report what that frees.
            MLXGPUExecutor.shared.sync { Self.diagnosticClearCompileCache() }
            releaseTrace("after compile cache clear")
            Task {
                try? await Task.sleep(for: .seconds(3))
                releaseTrace("3s after unload")
            }
        }
    }

    /// Unload memory attribution (`NOVAMLX_TRACE_RELEASE=1`): MLX active/cache,
    /// the process footprint, and which compiled decode traces are still live.
    private func releaseTrace(_ moment: String) {
        NovaMLXLog.info(
            "[ReleaseTrace] \(moment): active \(Memory.activeMemory / 1_048_576)MB, cache \(Memory.cacheMemory / 1_048_576)MB, peak \(Memory.peakMemory / 1_048_576)MB, footprint \(Self.processFootprintBytes() / 1_048_576)MB, live compiled segments: \(CompiledDecodeSegmentCache.liveSegmentDescription())"
        )
    }

    /// Diagnostics only: erase every entry of MLX's process-global compile cache
    /// (the compiled traces that pin the arrays they captured). Must run on the
    /// MLX executor thread so it cannot interleave with a compiled call.
    static func diagnosticClearCompileCache() {
        var compileCache = mlx_compile_cache_new()
        if mlx_detail_compile_cache(&compileCache) == 0 {
            _ = mlx_detail_compile_clear_cache(compileCache)
        }
        mlx_compile_cache_free(compileCache)
    }

    private static func processFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    public func getContainer(for modelId: String) -> ModelContainer? {
        pool.get(modelId)
    }

    public func getPrefixCacheStats(for modelId: String) -> PrefixCacheStats? {
        lock.withLock { prefixCacheManagers[modelId]?.getStats() }
    }

    public func clearPrefixCache(for modelId: String) {
        lock.withLock {
            prefixCacheManagers[modelId]?.clear()
            prefixCacheManagers["\(modelId)#ram"]?.clear()
        }
    }

    /// Override long-term prefix storage for this process. Nil fields keep
    /// the env / config-file / built-in fallback resolution. Existing
    /// managers keep the root they were created with; restart to move them.
    public func setPrefixCachePersistence(_ settings: PrefixCacheLocation.Persisted) {
        lock.withLock { prefixCacheExplicit = settings }
    }

    func getOrCreatePrefixCacheManager(modelId: String, ramOnly: Bool = false) -> PrefixCacheManager? {
        let key = ramOnly ? "\(modelId)#ram" : modelId
        let snapshot = lock.withLock { () -> (enabled: Bool, existing: PrefixCacheManager?, explicit: PrefixCacheLocation.Persisted) in
            (prefixCacheEnabled, prefixCacheManagers[key], prefixCacheExplicit)
        }
        // Operational kill switch (ServerConfig.prefixCacheEnabled). When
        // disabled, never instantiate or return a manager — callers should
        // treat `nil` as "no prefix cache for this request".
        guard snapshot.enabled else { return nil }
        if let existing = snapshot.existing { return existing }

        let resolved = PrefixCacheLocation.resolveProduction(explicit: snapshot.explicit)
        let config: PrefixCacheConfig
        if ramOnly {
            // Hybrid (GDN) models: the recurrent conv/state tensors are shared
            // references across blocks (COW), so the hot tier is cheap — but
            // serializing them per block through the durable store is what
            // killed workers before. RAM-only until durable learns to save the
            // fixed-size state once per chain.
            config = PrefixCacheConfig(
                blockSize: 64,
                maxBlocks: 4096,
                initialBlocks: 256,
                ssdCacheDir: nil,
                ssdMaxSizeBytes: 0,
                // Hybrid chains carry one shared recurrent snapshot (~150MB
                // for a 64-layer GDN model) plus KV slices; the stock 256MB
                // hot budget evicts mid-chain and every fetch misses.
                hotCacheMaxBytes: max(resolved.hotCacheMaxBytes, 1 << 30),
                ttl: resolved.ttlSeconds
            )
        } else {
            let ssdDir = PrefixCacheLocation.modelDirectory(modelId: modelId, root: resolved.root)
            config = PrefixCacheConfig(
                blockSize: 64,
                maxBlocks: 4096,
                initialBlocks: 256,
                ssdCacheDir: ssdDir,
                ssdMaxSizeBytes: resolved.ssdMaxSizeBytes,
                hotCacheMaxBytes: resolved.hotCacheMaxBytes,
                ttl: resolved.ttlSeconds
            )
        }
        let manager = PrefixCacheManager(config: config, modelName: modelId)
        NovaMLXLog.info(
            "[PrefixCache] \(modelId) ramOnly=\(ramOnly) root=\(resolved.root.path) ttl=\(Int(resolved.ttlSeconds))s "
                + "hot=\(resolved.hotCacheMaxBytes)"
        )
        return lock.withLock {
            guard prefixCacheEnabled else { return nil }
            if let existing = prefixCacheManagers[key] { return existing }
            prefixCacheManagers[key] = manager
            return manager
        }
    }

    /// Toggle the prefix cache subsystem at runtime. When disabled, all
    /// existing managers are cleared and removed; subsequent requests will
    /// not load or store anything via the prefix cache. Mirrors
    /// `ServerConfig.prefixCacheEnabled`.
    public func setPrefixCacheEnabled(_ enabled: Bool) {
        lock.withLock {
            prefixCacheEnabled = enabled
            if !enabled {
                for (_, mgr) in prefixCacheManagers {
                    mgr.clear()
                }
                prefixCacheManagers.removeAll()
            }
        }
        NovaMLXLog.info("[PrefixCache] Prefix cache subsystem \(enabled ? "enabled" : "disabled")")
    }

    public var isPrefixCacheEnabled: Bool {
        lock.withLock { prefixCacheEnabled }
    }

    public func cleanupOrphanedCacheDirs(downloadedModelIds: Set<String>) {
        let fm = FileManager.default
        let explicit = lock.withLock { prefixCacheExplicit }
        let cacheBase = PrefixCacheLocation.resolveProduction(explicit: explicit).root
        guard let contents = try? fm.contentsOfDirectory(at: cacheBase, includingPropertiesForKeys: nil) else { return }
        var cleaned = 0
        for dir in contents {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else { continue }
            let modelId = dir.lastPathComponent.replacingOccurrences(of: "_", with: "/")
            if !downloadedModelIds.contains(modelId) {
                try? fm.removeItem(at: dir)
                cleaned += 1
            }
        }
        if cleaned > 0 {
            NovaMLXLog.info("[PrefixCache] Cleaned \(cleaned) orphaned prefix cache directories")
        }
    }

    public func tokenizeMessages(_ messages: [ChatMessage], tokenizer: Tokenizer) -> [Int] {
        var allTokens: [Int] = []
        for msg in messages {
            if let content = msg.content {
                allTokens.append(contentsOf: tokenizer.encode(content))
            }
        }
        return allTokens
    }

    private func toSendable(_ value: Any) -> any Sendable {
        switch value {
        case let s as String: return s
        case let i as Int: return i
        case let d as Double: return d
        case let b as Bool: return b
        case let a as [Any]: return a.map { toSendable($0) } as any Sendable
        case let d as [String: Any]: return d.mapValues { toSendable($0) } as any Sendable
        default: return "\(value)"
        }
    }

    func buildUserInput(request: InferenceRequest, hasImages: Bool) async throws -> UserInput {
        let promptMessages = try promptMessages(for: request)
        let requestTools = getContainer(for: request.model)?.identifier.family == .flint
            ? FlintAlignment.effectiveTools(request)
            : request.tools
        let toolSpecs: [[String: any Sendable]]? = requestTools?.map { tool in
            tool.mapValues { toSendable($0) }
        }

        var additionalContext: [String: any Sendable]? = nil
        // Forward thinking-related kwargs to chat-template renderer.
        // Templates that don't reference these variables ignore them via
        // Jinja `is defined` semantics, so pass-through is safe across
        // families (Qwen / Gemma / Bailing / etc.).
        var ctx: [String: any Sendable] = [:]
        // Default to true when caller doesn't specify — most thinking-capable models
        // (Gemma4, Qwen3.x) expect enable_thinking=true. Templates that don't reference
        // the variable ignore it via Jinja `is defined` semantics.
        ctx["enable_thinking"] = request.enableThinking ?? true
        if let preserveThinking = request.preserveThinking {
            ctx["preserve_thinking"] = preserveThinking
        }
        if !ctx.isEmpty {
            additionalContext = ctx
        }

        if hasImages {
            let chatMessages = promptMessages.compactMap { msg -> Chat.Message? in
                let images: [UserInput.Image] = (msg.images ?? []).compactMap { urlString -> UserInput.Image? in
                    if urlString.hasPrefix("data:") {
                        let parts = urlString.split(separator: ",", maxSplits: 1)
                        guard parts.count == 2 else { return nil }
                        let base64Str = String(parts[1])
                        guard let data = Data(base64Encoded: base64Str) else { return nil }
                        guard let ciImage = CIImage(data: data) else { return nil }
                        return .ciImage(ciImage)
                    } else if urlString.hasPrefix("http") {
                        guard let url = URL(string: urlString) else { return nil }
                        return .url(url)
                    } else {
                        return .url(URL(fileURLWithPath: urlString))
                    }
                }
                return .user(msg.content ?? "", images: images)
            }
            return UserInput(prompt: .chat(chatMessages), tools: toolSpecs, additionalContext: additionalContext)
        } else {
            let messages: [Message] = promptMessages.map { msg in
                var m: Message = ["role": msg.wireRole ?? msg.role.rawValue, "content": msg.content ?? ""]
                if let tcId = msg.toolCallId { m["tool_call_id"] = tcId }
                if let name = msg.name { m["name"] = name }
                if let reasoning = msg.reasoningContent, !reasoning.isEmpty {
                    m["reasoning_content"] = reasoning
                }
                if let tcs = msg.toolCalls {
                    m["tool_calls"] = tcs.map(Self.toolCallMessageDict)
                }
                return m
            }
            return UserInput(prompt: .messages(messages), tools: toolSpecs, additionalContext: additionalContext)
        }
    }


    /// HF chat-template convention passes tool-call `arguments` as a dict
    /// (templates iterate `fn.arguments.items()`); the OpenAI wire format
    /// carries it as a JSON string. Parse when possible so GLM4/Flint-style
    /// templates render multi-turn tool history.
    nonisolated static func toolCallMessageDict(_ tc: ToolCallResult) -> [String: any Sendable] {
        var arguments: any Sendable = tc.arguments
        if let data = tc.arguments.data(using: .utf8),
           let parsed = try? JSONSerialization.jsonObject(with: data),
           let dict = parsed as? [String: any Sendable] {
            arguments = dict
        }
        return [
            "id": tc.id,
            "type": "function",
            "function": ["name": tc.functionName, "arguments": arguments] as [String: any Sendable],
        ]
    }

    private func deferredClearCache() {
        let shouldClear = lock.withLock { () -> Bool in
            deferredClearCounter += 1
            if deferredClearCounter >= deferredClearThreshold {
                deferredClearCounter = 0
                return true
            }
            return false
        }
        // Never call into MLX while holding `lock`. The enforcer and
        // checkMemoryFeasibility take the memory gate and may need this lock.
        if shouldClear {
            MLXMemoryGate.clearCache()
        }
    }

    private func createGenerationTicket(promptTokens: Int, maxTokens: Int, bytesPerToken: Int = 262_144) -> WiredMemoryTicket {
        // mlx-lm holds the wired limit at the recommended working set for the
        // whole generate. The shared sum policy adds the weight reservation to
        // a zero baseline, so the active generation ticket pulls the limit
        // down to about the weight size. A separate fixed policy is taken as
        // a max across policies. Putting this size on the sum policy would
        // exceed the cap and stall admission.
        if let recommended = GPU.maxRecommendedWorkingSetBytes(), recommended > 0 {
            return MLXLMCommon.WiredFixedPolicy(limit: recommended).ticket(size: 1, kind: .active)
        }
        let totalTokens = promptTokens + maxTokens
        let estimatedBytes = totalTokens * bytesPerToken
        return wiredPolicy.ticket(size: estimatedBytes, kind: .active)
    }

    /// Admit a wired reservation without blocking model load forever.
    /// `WiredMemoryTicket.start()` waits until `canAdmit` succeeds; if the
    /// working-set cap is already full that wait never ends.
    private static func startWiredReservation(
        _ ticket: WiredMemoryTicket,
        timeoutNanoseconds: UInt64 = 8_000_000_000
    ) async -> Bool {
        await withTaskGroup(of: Bool.self) { group in
            group.addTask {
                _ = await ticket.start()
                return true
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: timeoutNanoseconds)
                return false
            }
            let first = await group.next() ?? false
            group.cancelAll()
            return first
        }
    }

    /// Returns the approximate free physical memory (free + inactive + purgeable) in bytes.
    private static func getAvailablePhysicalMemory() -> UInt64 {
        let hostPort = mach_host_self()
        var pageSize: vm_size_t = 0
        host_page_size(hostPort, &pageSize)

        var hostInfo = vm_statistics64()
        var infoCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &hostInfo) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(infoCount)) {
                host_statistics64(hostPort, HOST_VM_INFO64, $0, &infoCount)
            }
        }
        guard result == KERN_SUCCESS else { return 0 }
        return UInt64(hostInfo.free_count + hostInfo.inactive_count + hostInfo.purgeable_count) * UInt64(pageSize)
    }

    /// Estimate model weight size from config.json params or directory size.
    /// Used by the pre-load memory gate to decide whether we need LRU eviction.
    public static func estimateModelWeightSize(at url: URL) -> UInt64? {
        // NovaMLX-TIE: for tiered models, eager load only pulls tier0 (embed +
        // norms + lm_head + per-layer norms). Per-shard weights stay on SSD,
        // lazy-loaded via sync hooks. Return tier0 size from manifest.
        let manifestURL = url.appendingPathComponent("tier-manifest.json")
        if FileManager.default.fileExists(atPath: manifestURL.path),
           let manifestData = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(TierManifest.self, from: manifestData) {
            // Tier 0 eager load + estimated peak Tier 1 cache (capped 4GB).
            let tier1PeakEstimate: UInt64 = 4 * 1024 * 1024 * 1024
            return UInt64(manifest.tier0Bytes) + tier1PeakEstimate
        }

        if DeepseekV41OfficialLoader.isOfficialCheckpoint(at: url) {
            // Expert SSD offload + Engram left on disk; matches oMLX ~25 GiB working set.
            return 32 * 1024 * 1024 * 1024
        }

        let configFile = url.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: configFile),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let numParams = json["num_params"] as? UInt64 {
            let dtype = json["torch_dtype"] as? String ?? "float16"
            let bytesPerParam: UInt64 = (dtype.contains("int8") || dtype.contains("q8")) ? 1 : 2
            return numParams * bytesPerParam
        }
        // Fallback: directory size (safetensors dominate)
        return FileManager.default.directorySize(at: url)
    }

    /// Evict LRU unpinned models until estimated new model fits under softLimitBytes.
    /// Returns true if enough headroom was freed, false otherwise.
    private func ensureMemoryHeadroom(neededBytes: UInt64, softLimitBytes: UInt64) async -> Bool {
        let maxIterations = 10
        for _ in 0..<maxIterations {
            let current = MLXMemoryGate.activeBytes()
            if current + neededBytes <= softLimitBytes { return true }
            let freed = pool.evictLRU()
            if freed == nil { break }
            try? await Task.sleep(nanoseconds: 200_000_000)  // 200ms settle for Metal
        }
        return MLXMemoryGate.activeBytes() + neededBytes <= softLimitBytes
    }

    /// Pre-emptive memory feasibility check — can this model be loaded?
    /// Returns nil if the model is already loaded or if info is unavailable.
    public func checkMemoryFeasibility(modelId: String, sizeBytes: UInt64, localURL: URL) async -> MemoryFeasibility? {
        // Already loaded — no need to check
        guard getContainer(for: modelId) == nil else { return nil }

        let maxGPU = GPU.maxRecommendedWorkingSetBytes().map { UInt64($0) } ?? 0
        guard maxGPU > 0 else { return nil }

        // Estimate weight size: prefer config.json, fall back to directory size or provided sizeBytes
        let estimatedBytes = Self.estimateModelWeightSize(at: localURL) ?? sizeBytes
        let modelMB = estimatedBytes / 1_048_576

        // Same safety margin logic as the pre-load gate (lines 678-686)
        let safetyMargin: UInt64
        if estimatedBytes > 30 * 1_073_741_824 {
            safetyMargin = 5 * 1_073_741_824
        } else if estimatedBytes > 20 * 1_073_741_824 {
            safetyMargin = UInt64(Double(estimatedBytes) * 0.3)
        } else {
            safetyMargin = UInt64(Double(estimatedBytes) * 0.2)
        }
        let neededBytes = estimatedBytes + safetyMargin

        let currentBytes = MLXMemoryGate.activeBytes()
        let available = currentBytes < maxGPU ? maxGPU - currentBytes : 0
        let gpuMB = maxGPU / 1_048_576
        let availableMB = available / 1_048_576

        if neededBytes > maxGPU {
            let neededMB = neededBytes / 1_048_576
            return MemoryFeasibility(
                canLoad: false,
                modelSizeMB: modelMB,
                availableMB: availableMB,
                gpuBudgetMB: gpuMB,
                reason: "Model peak (\(neededMB)MB) exceeds GPU budget (\(gpuMB)MB). Try: sudo sysctl iogpu.wired_limit_mb=\(min(maxGPU / 1_048_576 + 30000, ProcessInfo.processInfo.physicalMemory / 1_048_576 - 2048))"
            )
        }

        // Check against process soft limit if enforcer is active
        if let enforcer = memoryEnforcer {
            let status = await enforcer.status
            if status.enabled && status.softLimitBytes > 0 {
                if currentBytes + neededBytes > status.softLimitBytes {
                    // Would need LRU eviction — borderline
                    let freeAfterEvict = status.softLimitBytes > currentBytes
                        ? (status.softLimitBytes - currentBytes) / 1_048_576 : 0
                    let neededMB = neededBytes / 1_048_576
                    if freeAfterEvict >= neededMB {
                        return MemoryFeasibility(
                            canLoad: true,
                            modelSizeMB: modelMB,
                            availableMB: availableMB,
                            gpuBudgetMB: gpuMB,
                            reason: "Loadable after evicting other models (need \(neededMB)MB, \(freeAfterEvict)MB available after LRU eviction)"
                        )
                    } else {
                        return MemoryFeasibility(
                            canLoad: false,
                            modelSizeMB: modelMB,
                            availableMB: availableMB,
                            gpuBudgetMB: gpuMB,
                            reason: "Insufficient memory: need \(neededMB)MB, only \(freeAfterEvict)MB available after full LRU eviction"
                        )
                    }
                }
            }
        }

        return MemoryFeasibility(
            canLoad: true,
            modelSizeMB: modelMB,
            availableMB: availableMB,
            gpuBudgetMB: gpuMB
        )
    }

    public func preflightCheck(modelId: String, promptTokens: Int, maxTokens: Int) async throws {
        guard let maxGPU = GPU.maxRecommendedWorkingSetBytes(), maxGPU > 0 else { return }

        guard let container = getContainer(for: modelId) else { return }

        let adminOverride = container.kvMemoryOverride
        let autoCalculated = container.config.kvMemoryBytesPerToken
        let bytesPerToken = adminOverride ?? autoCalculated ?? 262144

        // Use budgetTracker's committed bytes (accurate) instead of MLX.Memory.activeMemory (unreliable)
        let budgetMetrics = await budgetTracker.metrics
        let currentCommitted = budgetMetrics.weightsMemoryBytes + budgetMetrics.committedKVBytes
        let estimatedKVBytes = UInt64(promptTokens + maxTokens) * UInt64(bytesPerToken)
        let projectedTotal = currentCommitted + estimatedKVBytes

        // Soft cap at 45% — early warning before hitting hard 50% MLX limit
        let safeLimit = UInt64(maxGPU) * 45 / 100

        guard projectedTotal <= safeLimit else {
            let neededMB = projectedTotal / 1024 / 1024
            let limitMB = safeLimit / 1024 / 1024
            NovaMLXLog.warning("[Engine] Preflight REJECTED: model=\(modelId), estimated=\(neededMB)MB, limit=\(limitMB)MB, committed=\(currentCommitted / 1024 / 1024)MB, kvEstimate=\(estimatedKVBytes / 1024 / 1024)MB, bytesPerToken=\(bytesPerToken)")
            throw NovaMLXError.inferenceFailed(
                "Insufficient GPU memory: estimated \(neededMB)MB needed, limit \(limitMB)MB. Committed: \(currentCommitted / 1024 / 1024)MB"
            )
        }

        NovaMLXLog.info("[Engine] Preflight OK: model=\(modelId), projected=\(projectedTotal / 1024 / 1024)MB, limit=\(safeLimit / 1024 / 1024)MB, committed=\(currentCommitted / 1024 / 1024)MB, bytesPerToken=\(bytesPerToken)")
    }

    /// Compute effective bytesPerToken for a model, factoring in TurboQuant compression.
    /// Returns raw FP16 bytesPerToken when TurboQuant is not configured.
    public func effectiveBytesPerToken(modelId: String) -> Int {
        guard let container = getContainer(for: modelId) else { return 262_144 }
        let raw = container.kvMemoryOverride ?? container.config.kvMemoryBytesPerToken ?? 262_144

        // Factor in TurboQuant compression
        if let turboConfig = turboQuantService.getConfig(forModel: modelId) {
            let compressionRatio = Double(16) / Double(turboConfig.bits)
            return max(1, Int(Double(raw) / compressionRatio))
        }

        // Also check per-model config kvBits
        if let kvBits = container.config.kvBits, kvBits < 16 {
            let compressionRatio = Double(16) / Double(kvBits)
            return max(1, Int(Double(raw) / compressionRatio))
        }

        return raw
    }

    /// Estimate total tokens for a request (prompt + max output).
    /// Prompt tokens are already in activeMemory, so we only budget for output tokens.
    ///
    /// Flint with an omitted `max_tokens` later fills the remaining context
    /// (`outputTokenBudget`). This estimate stays on the ModelConfig default
    /// so admission does not reserve a full window up front. `preflightCheck`
    /// still sees the resolved budget and can refuse it.
    public func estimateRequestTokens(modelId: String, request: InferenceRequest) -> Int {
        let maxTokens = request.maxTokens ?? getContainer(for: modelId)?.config.maxTokens ?? 4096
        let promptGuess = request.messages.reduce(0) { $0 + ($1.content?.count ?? 0) } / 4
        return maxTokens + promptGuess
    }

    /// Flint with an omitted `max_tokens` fills the remaining context window
    /// (`rec` `server.py`). Other families keep ModelConfig (normally 2048).
    func outputTokenBudget(
        request: InferenceRequest,
        config: ModelConfig,
        promptTokens: Int
    ) throws -> Int {
        let contextLength = settingsProvider?(request.model)?.maxContextWindow ?? config.contextLength
        let budget = try FlintAlignment.outputTokenBudget(
            family: config.identifier.family,
            requested: request.maxTokens,
            promptTokens: promptTokens,
            contextLength: contextLength,
            fallback: config.maxTokens
        )
        if config.identifier.family == .flint, request.maxTokens == nil {
            NovaMLXLog.info(
                "[Flint] omitted max_tokens fills remaining context \(budget) (prompt \(promptTokens), window \(contextLength))"
            )
        }
        return budget
    }

    /// Messages the chat template should see. Flint sanitizes role/think
    /// injections and rejects a custom stop while structural grammar is on.
    func promptMessages(for request: InferenceRequest) throws -> [ChatMessage] {
        guard let container = getContainer(for: request.model),
              container.identifier.family == .flint
        else {
            return request.messages
        }
        try FlintAlignment.validate(request: request, config: container.config)
        return try FlintAlignment.prepareMessages(request: request)
    }

    func buildGenerateParameters(
        request: InferenceRequest, config: ModelConfig, settings: ModelSettings? = nil,
        outputBudget: Int? = nil
    ) -> GenerateParameters {
        let temperature = Float(request.temperature ?? config.temperature)
        let maxTokens = outputBudget ?? request.maxTokens ?? config.maxTokens
        let topP = Float(request.topP ?? config.topP)
        let topK = request.topK ?? config.topK
        let minP = request.minP ?? config.minP

        var params = GenerateParameters(
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP
        )

        let repPenalty = request.repetitionPenalty ?? (config.repeatPenalty != 1.0 ? config.repeatPenalty : nil)
        if let repPenalty, repPenalty != 1.0 {
            params.repetitionPenalty = repPenalty
            params.repetitionContextSize = config.repeatLastN
        }

        let freq = request.frequencyPenalty ?? config.frequencyPenalty
        if freq != 0 {
            params.frequencyPenalty = freq
        }

        if let pres = request.presencePenalty, pres != 0 {
            params.presencePenalty = pres
        }

        if let settings {
            turboQuantService.applyToGenerateParameters(&params, modelId: config.identifier.id, settings: settings)
        } else if let fetchedSettings = settingsProvider?(config.identifier.id) {
            turboQuantService.applyToGenerateParameters(&params, modelId: config.identifier.id, settings: fetchedSettings)
        } else {
            let familyOpt = ModelFamilyRegistry.shared.optimization(
                for: config.identifier.id, family: config.identifier.family)
            if params.kvBits == nil, let defaultBits = familyOpt.defaultKVBits {
                params.kvBits = defaultBits
                params.kvGroupSize = familyOpt.safeGroupSize()
            }
            if params.kvBits == nil, let kvBits = config.kvBits {
                params.kvBits = kvBits
                params.kvGroupSize = config.kvGroupSize
            }
        }

        let familyOpt = ModelFamilyRegistry.shared.optimization(
            for: config.identifier.id, family: config.identifier.family)
        if config.identifier.family == .glm {
            params.prefill.stepSize = Glm5ChatDecode.prefillChunk
        } else {
            params.prefill.stepSize = ResourceLimits.prefillStepSize(
                hasLinearAttention: config.hasLinearAttention,
                familyDefault: familyOpt.prefillStepSize
            )
        }
        if config.hasLinearAttention {
            // Keep KV in fp16 through GDN prefill so full-attn layers use
            // flash SDPA. 4-bit KV from token 0 was the 16k TTFT cliff.
            if params.kvBits != nil {
                params.quantizedKVStart = max(
                    params.quantizedKVStart, ResourceLimits.hybridQuantizedKVStart)
            }
            NovaMLXLog.info(
                "[Engine] hybrid prefill step=\(params.prefill.stepSize ?? 0) "
                    + "kvBits=\(params.kvBits?.description ?? "nil") "
                    + "quantizedKVStart=\(params.quantizedKVStart)"
            )
        }

        if config.identifier.family == .flint {
            MLXRandom.seed(FlintAlignment.resolvedSeed(
                requestSeed: request.seed, modelSeed: config.seed))
        } else if let seed = request.seed ?? config.seed {
            MLXRandom.seed(seed)
        }

        return params
    }

    /// Prompt tokens from `prepare` are an `MLXArray` that may have been born
    /// off the MLX pthread. Rebuild them on that pthread so prefill's
    /// `async_eval` uses the same `Stream.gpu` load primed.
    private func glmReboundInput(
        _ input: LMInput,
        family: ModelFamily,
        mlxContainer: MLXLMCommon.ModelContainer
    ) async -> LMInput {
        guard family == .glm else { return input }
        let boxed = SendableBox(input.text.tokens)
        let ids = await mlxContainer.perform { (_: ModelContext) in
            boxed.value.asArray(Int32.self)
        }
        return MLXGPUExecutor.shared.sync {
            NovaMLXLog.info(
                "[MLXGPU] glm prompt rebound pthread=\(MLXGPUExecutor.pthreadLabel()) stream=\(Stream.gpu) tokens=\(ids.count)"
            )
            return LMInput(tokens: MLXArray(ids))
        }
    }

    /// Flint serial decode uses a resident packet when the route allows it.
    /// Greedy with no grammar stays on the device argmax packet. Grammar and
    /// recommended sampling use the filtered packet (processor mask, then the
    /// request sampler) at the same width. Every other request keeps
    /// `TokenIterator`.
    static func openDecodeIterator(
        input: LMInput,
        model: any LanguageModel,
        cache: [KVCache]?,
        processor: (any LogitProcessor)?,
        sampler: LogitSampler,
        parameters: GenerateParameters,
        maxTokens: Int?,
        request: InferenceRequest,
        stopIds: [Int]
    ) throws -> any TokenIteratorProtocol {
        let grammar = request.jsonSchemaDef != nil
            || request.responseFormat == .jsonObject
            || request.regexPattern != nil
            || request.gbnfGrammar != nil
        let policy = FlintChatDecode.Policy(
            temperature: parameters.temperature,
            topP: parameters.topP,
            topK: parameters.topK,
            minP: parameters.minP,
            frequencyPenalty: parameters.frequencyPenalty ?? 0,
            repetitionPenalty: parameters.repetitionPenalty ?? 0,
            presencePenalty: parameters.presencePenalty ?? 0,
            wantsLogprobs: request.includeLogprobs,
            batchWidth: 1,
            usesGrammar: grammar,
            usesStructuralGrammar: FlintChatDecode.processorUsesStructuralGrammar(processor))
        if let flint = model as? FlintModel {
            let effectiveStops = policy.usesStructuralGrammar
                ? Array(Set(FlintChatDecode.grammarStopIds).union(stopIds))
                : stopIds
            switch FlintChatDecode.residentRoute(policy) {
            case .greedyDevice:
                NovaMLXLog.info(
                    "[Flint] serial decode will use the greedy resident packet when the rec session is live")
                return try FlintGreedyTokenIterator(
                    input: input,
                    model: flint,
                    cache: cache,
                    processor: processor,
                    prefill: parameters.prefill,
                    maxTokens: maxTokens,
                    eosTokenIds: effectiveStops)
            case .filtered:
                FlintChatDecode.noteFilteredPacket(
                    temperature: parameters.temperature,
                    topP: parameters.topP,
                    topK: parameters.topK,
                    grammar: policy.usesStructuralGrammar,
                    presence: policy.presencePenalty)
                return try FlintGreedyTokenIterator(
                    input: input,
                    model: flint,
                    cache: cache,
                    processor: processor,
                    sampler: sampler,
                    prefill: parameters.prefill,
                    maxTokens: maxTokens,
                    eosTokenIds: effectiveStops)
            case .singleStep:
                break
            }
        }
        // Ling 3.x native MTP (opt-in, NOVAMLX_BAILINGV3_MTP=1): the pack's NextN head
        // drafts, the trunk verifies a block per round (BailingV3MtpTokenIterator).
        // Greedy only; a cache that already holds a prefix hit is left to the plain
        // iterator. Opt-in because the eager block verify costs ~2.2 decode steps per
        // round while depth 1 yields ~1.8 tokens (measured slower than plain decode).
        if let ling = model as? BailingMoeV3Model, ling.nativeMtpAvailable, !grammar,
           parameters.temperature == 0, request.useNativeMtp != false,
           ProcessInfo.processInfo.environment["NOVAMLX_BAILINGV3_MTP"] == "1",
           cache == nil || cache!.allSatisfy({ $0.offset == 0 })
        {
            do {
                let iterator = try BailingV3MtpTokenIterator(
                    input: input, model: ling, cache: cache, processor: processor,
                    parameters: parameters, maxTokens: maxTokens)
                NovaMLXLog.info(
                    "[MTP:\(request.id.uuidString.prefix(8))] Ling native MTP: draft depth \(max(1, ling.mtpBlockSize - 1)) + bonus, greedy verify"
                )
                return iterator
            } catch {
                NovaMLXLog.warning(
                    "[MTP:\(request.id.uuidString.prefix(8))] native MTP unavailable (\(error)); plain decode"
                )
            }
        }
        // Qwen4-35B-A3B native MTP head (Qwen4MtpTokenIterator): opt-in, greedy text
        // only, depth Qwen4MtpTokenIterator.defaultDepth. The block verify is not
        // token-identical to serial decode (bf16 logits), and prose prompts accept
        // too little to pay for it — hence opt-in rather than on by default.
        if Qwen4MtpRouting.isQwen4(model),
           let mtp = model as? Qwen4MtpTokenIterator.Model
        {
            let cacheSafe = cache.map { c in
                c.allSatisfy { $0.offset == 0 } && Qwen4MtpTokenIterator.supportsRollback(c)
            } ?? true
            let decision = Qwen4MtpRouting.decide(
                headPresent: mtp.mtpBlockSize >= 2,
                cacheRollbackSafe: cacheSafe,
                temperature: parameters.temperature,
                hasGrammar: grammar,
                optIn: request.useNativeMtp == true,
                switchOff: request.useNativeMtp == false)
            if decision.enabled {
                do {
                    let iterator = try Qwen4MtpTokenIterator(
                        input: input, model: mtp, cache: cache, processor: processor,
                        parameters: parameters, maxTokens: maxTokens)
                    NovaMLXLog.info(
                        "[MTP:\(request.id.uuidString.prefix(8))] Qwen4 native MTP: draft depth \(Qwen4MtpTokenIterator.defaultDepth) + bonus, greedy verify")
                    return iterator
                } catch {
                    NovaMLXLog.warning(
                        "[MTP:\(request.id.uuidString.prefix(8))] Qwen4 native MTP unavailable (\(error)); plain decode")
                }
            }
        }
        return try TokenIterator(
            input: input, model: model, cache: cache,
            processor: processor, sampler: sampler, maxTokens: maxTokens)
    }

    /// Native MTP head size of a loaded model, 0 when it has none.
    ///
    /// This module declares its own `MtpTarget` / `MtpDrafter` (DeepSeek V4), which
    /// shadow MLXLMCommon's inside NovaMLXEngine. An unqualified cast therefore only
    /// ever matched DeepSeek and reported every mlx-lm head (Qwen4, Qwen3.5, HyV4)
    /// as absent: `hasNativeMtp` was false and the Qwen4 MTP route never saw one.
    static func mtpHeadBlock(_ model: any LanguageModel) -> Int {
        if let drafter = model as? any MLXLMCommon.MtpDrafter {
            return max(drafter.mtpBlockSize, NovaMtpHeadBlock(model))
        }
        return NovaMtpHeadBlock(model)
    }

    private static func NovaMtpHeadBlock(_ model: any LanguageModel) -> Int {
        (model as? any MtpDrafter)?.mtpBlockSize ?? 0
    }

    /// The model can verify drafts for a native MTP head (either protocol family).
    static func isMtpTargetModel(_ model: any LanguageModel) -> Bool {
        model is any MLXLMCommon.MtpTarget || model is any MtpTarget
    }

    /// Drop n-gram completions without touching the step when nothing repeats.
    static func banRepeatedNGrams(_ logits: MLXArray, generated: [Int], eos: Set<Int>) -> MLXArray {
        let banned = UnlimitedOCRGeneration.bannedNextTokens(generated, eos: eos)
        guard !banned.isEmpty else { return logits }
        let vocab = logits.dim(-1)
        var keep = [Bool](repeating: true, count: vocab)
        for id in banned where id >= 0 && id < vocab {
            keep[id] = false
        }
        var shape = [Int](repeating: 1, count: max(logits.ndim - 1, 0))
        shape.append(vocab)
        let allowed = MLXArray(keep).reshaped(shape)
        let blocked = MLXArray(-Float.infinity).asType(logits.dtype)
        return MLX.where(allowed, logits, blocked)
    }

    static func chatStopIds(modelConfig: ModelConfiguration, container: ModelContainer) -> [Int] {
        var ids = defensiveEosTokenIds(for: modelConfig, container: container)
        if let eos = container.tokenizer?.eosTokenId {
            ids.insert(eos)
        }
        if container.identifier.family == .flint {
            ids.formUnion(FlintChatDecode.hostFinishStopIds(
                checkpoint: container.flintFinishStopIds,
                tokenizerEOS: container.tokenizer?.eosTokenId))
        }
        return Array(ids)
    }

    // MARK: - Control Token Stop Detection

    private static let controlTokenLock = NSLock()
    private nonisolated(unsafe) static var _controlTokenCache: [String: [String]] = [:]

    /// Get cached control tokens for a model, extracting if needed
    static func controlTokensForModel(modelId: String) -> [String] {
        controlTokenLock.lock()
        if let cached = _controlTokenCache[modelId] {
            controlTokenLock.unlock()
            return cached
        }
        controlTokenLock.unlock()

        let tokens = ModelContainer.extractControlTokens(for: modelId)

        controlTokenLock.lock()
        _controlTokenCache[modelId] = tokens
        controlTokenLock.unlock()
        if !tokens.isEmpty {
            NovaMLXLog.info("[ControlTokens] Detected \(tokens.count) control tokens for \(modelId)")
        }
        return tokens
    }

    // MARK: - Defensive EOS injection (todo.markdown §2.9)
    //
    // If a model's `config.json` ships with a malformed or missing
    // `eos_token_id`, generation never halts and silently consumes the entire
    // `maxTokens` budget. The original Gemma-4 VLM `<turn|>` bug (todo.markdown
    // §5 row 1) was masked by `eos_token_id: [1, 106]` being correct in the
    // canonical config; a future quant author shipping `eos_token_id: []` (or
    // omitting 106) would re-open it.
    //
    // This helper unions the upstream-derived EOS set with hardcoded
    // family-specific canonical stop tokens. It logs a warning the first time
    // injection actually adds something for a given modelId, so we can detect
    // malformed quants in the wild via `~/.nova/novamlx.log`.
    //
    // Currently only Gemma is hardcoded — extend the switch as new families
    // surface canonical stop tokens that warrant defense.
    static let defensiveEosWarningLock = NSLock()
    nonisolated(unsafe) static var defensiveEosWarnedModels: Set<String> = []

    /// Returns `modelConfig.eosTokenIds` unioned with family-specific canonical
    /// stop tokens. Logs once-per-modelId when injection was needed.
    static func defensiveEosTokenIds(
        for modelConfig: ModelConfiguration,
        container: ModelContainer
    ) -> Set<Int> {
        var ids = modelConfig.eosTokenIds

        switch container.identifier.family {
        case .gemma:
            // Gemma 2/3/4 canonical: <bos>=1, <end_of_turn>=106. Both ship in
            // the official `eos_token_id: [1, 106]`. Empty / missing → silent
            // runaway VLM generation (token 106 never triggers stop).
            let canonical: Set<Int> = [1, 106]
            let missing = canonical.subtracting(ids)
            if !missing.isEmpty {
                warnDefensiveEosInjection(
                    modelId: container.identifier.id,
                    family: "gemma",
                    missing: missing
                )
                ids.formUnion(canonical)
            }
        case .flint:
            // Flint canonical: <|end_of_text|>=150001 plus the role headers
            // <|user|>=150003, <|observation|>=150005, <|developer|>=150018 —
            // generating the next turn's header is the stop signal.
            let canonical: Set<Int> = [150001, 150003, 150005, 150018]
            let missing = canonical.subtracting(ids)
            if !missing.isEmpty {
                warnDefensiveEosInjection(
                    modelId: container.identifier.id,
                    family: "flint",
                    missing: missing
                )
                ids.formUnion(canonical)
            }
        default:
            // Other families: no defensive defaults today. Add cases here if a
            // family surfaces canonical stop tokens that aren't reliably
            // present in upstream `config.json`.
            break
        }

        return ids
    }

    private static func warnDefensiveEosInjection(
        modelId: String,
        family: String,
        missing: Set<Int>
    ) {
        defensiveEosWarningLock.lock()
        defer { defensiveEosWarningLock.unlock() }
        guard !defensiveEosWarnedModels.contains(modelId) else { return }
        defensiveEosWarnedModels.insert(modelId)
        let sorted = missing.sorted()
        NovaMLXLog.warning(
            "[DefensiveEOS] \(modelId): config.json eos_token_id missing canonical \(family) stop token(s) \(sorted) — auto-injecting. The model's config.json may be malformed; consider re-quantizing or reporting to the model author."
        )
    }

    /// Test-only hook: clear the once-per-model warning cache so tests can
    /// re-trigger the warning path on the same modelId.
    static func _resetDefensiveEosWarningCache() {
        defensiveEosWarningLock.lock()
        defer { defensiveEosWarningLock.unlock() }
        defensiveEosWarnedModels.removeAll()
    }

    private func buildTurnStopProcessor(
        modelId: String,
        container: ModelContainer?,
        tokenizer: Tokenizer,
        modelConfig: ModelConfiguration
    ) -> TurnStopProcessor? {
        // Prefer container's processor-refined control tokens (which exclude
        // structural tokens like <|channel> for channel-thinking models).
        // Fall back to the static extraction if container isn't available.
        if UnlimitedOCRGeneration.preservesLayoutTags(modelId: modelId) {
            // Tokenizer specials include `<table>`, `<tr>`, `<|det|>`, and
            // `<PAGE>`. Treating them as turn stops ends the page at the
            // first row. Real EOS ids still halt the sampler, and the
            // n-gram ban below stops a repeat from running out max_tokens.
            // Skipping the string scan also avoids a host decode every step.
            return nil
        }
        let patterns = (container?.controlTokens ?? Self.controlTokensForModel(modelId: modelId))
            .filter { !SharedControlTokenLogic.isThinkingStopPattern($0) }
        guard !patterns.isEmpty else { return nil }

        var eosIds = Set<Int>()
        if let eosId = tokenizer.eosTokenId { eosIds.insert(eosId) }
        // §2.9: defensive injection of family-canonical stop tokens.
        if let container = container {
            eosIds.formUnion(Self.defensiveEosTokenIds(for: modelConfig, container: container))
        } else {
            eosIds.formUnion(modelConfig.eosTokenIds)
        }

        let hallucinationPatterns = container?.chatTemplateProcessor?.hallucinationPatterns() ?? []

        return TurnStopProcessor(
            stopPatterns: patterns,
            eosTokenIds: eosIds,
            hallucinationPatterns: hallucinationPatterns,
            decode: tokenizer.decode
        )
    }

    /// Compose a base processor (repetition penalty), optional turn stop processor,
    /// and optional thinking-budget processor into a single LogitProcessor chain.
    ///
    /// `request` and `parameters` may be omitted to skip thinking-budget construction
    /// (used by call sites that don't have request context, such as warmup paths).
    /// All non-budget call sites historically passed only base + turnStop; the budget
    /// slot is opt-in via the request-aware overload below.
    private func composeWithTurnStop(
        baseProcessor: (any LogitProcessor)?,
        modelId: String,
        container: ModelContainer?,
        tokenizer: Tokenizer,
        modelConfig: ModelConfiguration,
        request: InferenceRequest? = nil,
        parameters: GenerateParameters? = nil
    ) -> (any LogitProcessor)? {
        let tsp = buildTurnStopProcessor(
            modelId: modelId,
            container: container,
            tokenizer: tokenizer,
            modelConfig: modelConfig
        )
        let budget: ThinkingBudgetProcessor?
        if let request = request, let parameters = parameters {
            budget = buildThinkingBudgetProcessor(
                request: request,
                container: container,
                tokenizer: tokenizer,
                parameters: parameters,
                modelConfig: modelConfig
            )
        } else {
            budget = nil
        }

        let flintGrammar = flintStructuralProcessor(
            container: container, tokenizer: tokenizer, request: request)
        if flintGrammar != nil {
            // Penalty stays in the penalty slot. Flint grammar owns the mask.
            return ComposedLogitProcessor.compose(
                grammar: flintGrammar,
                penalty: baseProcessor,
                turnStop: tsp,
                thinkingBudget: budget
            )
        }
        return ComposedLogitProcessor.compose(
            grammar: baseProcessor,
            turnStop: tsp,
            thinkingBudget: budget
        )
    }

    /// Serial-path mask for Flint chat. Nil for every other family, and for
    /// Flint requests that opt out (custom stop, JSON/regex/GBNF).
    private func flintStructuralProcessor(
        container: ModelContainer?,
        tokenizer: Tokenizer,
        request: InferenceRequest?
    ) -> FlintGrammarLogitProcessor? {
        guard container?.identifier.family == .flint else { return nil }
        let grammar: FlintStructuralGrammar?
        if let request {
            grammar = FlintChatDecode.structuralGrammar(
                tools: request.tools,
                stop: request.stop,
                hasRequestConstraint: FlintChatDecode.requestHasOtherConstraint(request),
                enforceToolSchemas: request.enforceToolSchemas)
        } else {
            grammar = FlintStructuralGrammar(allowsTools: false)
        }
        guard let grammar else { return nil }
        if request != nil {
            NovaMLXLog.info(
                "[Flint] structural grammar on (official rec flint shape). A second <think> is masked. ThinkReentryGuard is idle for this request.")
        }
        if grammar.toolSchema != nil {
            NovaMLXLog.info(
                "[Flint] tool schema grammar on (host FSM, not xgrammar). Argument shapes are masked, including strict:false tools when enforce_tool_schemas is set.")
        }
        return FlintGrammarLogitProcessor(grammar: grammar) { id in
            tokenizer.decode([id])
        }
    }

    /// Build a `ThinkingBudgetProcessor` if the request + model state warrant it.
    ///
    /// **Activation rules:**
    ///  1. Opt-out: returns nil if `request.enableThinking == false` or
    ///     `request.thinkingBudget == 0` (explicit disable).
    ///  2. Explicit budget: returns processor with `request.thinkingBudget`
    ///     when > 0, regardless of temperature or family.
    ///  3. Smart default: when the model is a thinking model AND the user did
    ///     not specify a budget, apply an automatic cap. `temperature == 0`
    ///     uses `min(1024, max(256, maxTokens / 2))`. Other temperatures use
    ///     `min(256, max(128, maxTokens / 8))`.
    ///  4. Flint exception: family `.flint` (and an unresolved Flint repo id)
    ///     receives no automatic cap. Official Recursive `rec` and HF Flint
    ///     have no separate reasoning budget — only `max_tokens`. Pass
    ///     `thinking_budget` to opt in.
    ///  5. Returns nil if no close-marker token can be resolved from the
    ///     tokenizer (model has no recognizable thinking format, or close
    ///     markers are multi-token like Harmony's `<|channel|>final<|message|>`
    ///     which require state-machine tracking — out of scope for the
    ///     single-token-mask processor).
    private func buildThinkingBudgetProcessor(
        request: InferenceRequest,
        container: ModelContainer?,
        tokenizer: Tokenizer,
        parameters: GenerateParameters,
        modelConfig: ModelConfiguration
    ) -> ThinkingBudgetProcessor? {
        let modelId = container?.identifier.id ?? request.model
        let family = container?.identifier.family
        let temperature = parameters.temperature
        let maxTokens = parameters.maxTokens ?? container?.config.maxTokens ?? 4096
        let automatic = ThinkingBudgetPolicy.allowsAutomaticBudget(family: family, modelId: modelId)
        // Disk read only when an omitted budget might still smart-default.
        let hasExplicit = request.thinkingBudget.map { $0 > 0 } ?? false
        let optedOut = request.enableThinking == false || request.thinkingBudget == 0
        let isThinking = !optedOut && !hasExplicit && automatic
            && ModelContainer.detectThinkingModel(for: modelId)
        let effective = ThinkingBudgetPolicy.effectiveBudget(
            requested: request.thinkingBudget,
            enableThinking: request.enableThinking,
            family: family,
            modelId: modelId,
            isThinkingModel: isThinking,
            temperature: temperature,
            maxTokens: maxTokens
        )

        guard let budget = effective, budget > 0 else { return nil }

        let closeIds = ThinkingCloseMarkerResolver.resolveCloseTokenIds(
            for: tokenizer, modelId: modelId
        )
        if closeIds.isEmpty {
            // No single-token close marker — log once at info level so the
            // explicit-budget user knows the request silently degraded to
            // unbounded thinking.
            if request.thinkingBudget != nil {
                NovaMLXLog.info(
                    "[ThinkingBudget] \(modelId): explicit thinkingBudget=\(budget) requested but no single-token close marker resolvable from tokenizer (Harmony / multi-token formats not yet supported). Budget will not be enforced."
                )
            }
            return nil
        }

        if request.thinkingBudget == nil {
            // Smart-default applied — log so users on temp=0 + thinking can
            // see this in `~/.nova/novamlx.log` and understand what happened.
            // Logged at info level (one line per request) — avoids surprise
            // without spamming.
            NovaMLXLog.info(
                "[ThinkingBudget] \(modelId): thinking model detected (temp=\(String(format: "%.2f", temperature))) — applying smart-default budget=\(budget) (closeIds=\(closeIds.sorted())). Set thinking_budget=0 to disable, or set thinking_budget=N for a custom budget."
            )
        }

        var eosIds = Set<Int>()
        if let eos = tokenizer.eosTokenId { eosIds.insert(eos) }
        if let container {
            eosIds.formUnion(Self.defensiveEosTokenIds(for: modelConfig, container: container))
        } else {
            eosIds.formUnion(modelConfig.eosTokenIds)
        }
        return ThinkingBudgetProcessor(
            budget: budget,
            closeTokenIds: closeIds,
            modelId: modelId,
            eosTokenIds: eosIds,
            minResponseTokens: 24
        )
    }

    static func trimControlTokens(_ text: String, patterns: [String]) -> String {
        guard !patterns.isEmpty else { return text }
        var result = text
        for pattern in patterns {
            if SharedControlTokenLogic.isThinkingStopPattern(pattern) { continue }
            if let range = result.range(of: pattern) {
                result = String(result[..<range.lowerBound])
            }
        }
        return result
    }

    /// Regex-based scrub: strip any <|xxx|>, <|xxx>, or <|xxx\n patterns from output.
    /// Catches multi-token control sequences (mask_start, tool_call, tool_code, etc.)
    /// that aren't registered as special tokens in the tokenizer.
    /// The loose pattern catches partial tokens that span decode boundaries.
    /// Excludes thinking markers (<|begin_of_thought|>, <|end_of_thought|>) which
    /// ThinkingParser needs to see for correct thinking/content partitioning.
    private static let thinkingMarkerWords: Set<String> = [
        "begin_of_thought", "end_of_thought",
        "begin_of_think", "end_of_think",
        "think", "/think",
        "thinking", "/thinking",
    ]

    static let controlTokenRegex: NSRegularExpression = {
        try! NSRegularExpression(pattern: "(?:<\\|[a-zA-Z_/][a-zA-Z0-9_/]*(?:\\|>|>|\\n|\\s))|(?:<[a-zA-Z_/][a-zA-Z0-9_/]*\\|>)")
    }()

    /// Regex: matches <|channel|>word<|message|> — Harmony channel+type+message structure
    private static let channelMessageRegex: NSRegularExpression = {
        try! NSRegularExpression(pattern: "<\\|channel\\|>\\w+<\\|message\\|>")
    }()

    /// Regex: matches <|start|>word<|message|> — Harmony start+role+message structure
    private static let startMessageRegex: NSRegularExpression = {
        try! NSRegularExpression(pattern: "<\\|start\\|>\\w+<\\|message\\|>")
    }()

    /// Regex: matches Gemma-4 channel-thought block <|channel>thought\n...<channel|>.
    /// The asymmetric markers (<|channel> vs <channel|>) wrap reasoning content;
    /// captured content is normalized into <think>...</think> so ThinkingParser
    /// extracts it as reasoning_content. dotMatchesLineSeparators allows multi-line
    /// reasoning spans to be captured in one match.
    static let gemmaChannelThoughtRegex: NSRegularExpression = {
        try! NSRegularExpression(
            pattern: "<\\|channel>thought\\n([\\s\\S]*?)<channel\\|>",
            options: [.dotMatchesLineSeparators]
        )
    }()

    /// Known Harmony-format channel type words and role names that can be left behind
    /// when streaming scrubs <|channel|> and <|message|> individually.
    public static let harmonyResidueWords: Set<String> = [
        "analysis", "final", "commentary",     // channel types
        "user", "assistant", "system", "developer",  // roles
    ]

    static func scrubControlTokens(_ text: String) -> String {
        // Pre-pass: Gemma-4 channel-thought normalization.
        // Pattern <|channel>thought\n...<channel|> wraps reasoning content. Convert
        // it to <think>...</think> so ThinkingParser can extract reasoning_content.
        // The pattern is highly specific (single-pipe asymmetric channel markers +
        // literal "thought\n" prefix + matching <channel|> close) and does not
        // collide with other families. Harmony uses <|channel|>type<|message|>
        // (double-pipe), Qwen/DeepSeek use <think>, etc. Safe no-op for non-Gemma-4.
        var result = text
        if result.contains("<|channel>thought") {
            let nsRange = NSRange(result.startIndex..., in: result)
            let matches = gemmaChannelThoughtRegex.matches(in: result, range: nsRange)
            for match in matches.reversed() where match.numberOfRanges >= 2 {
                if let full = Range(match.range, in: result),
                   let inner = Range(match.range(at: 1), in: result) {
                    let reasoning = String(result[inner])
                    result.replaceSubrange(full, with: "<think>" + reasoning + "</think>")
                }
            }
        }

        // Pre-pass: Harmony (gpt-oss) channel normalization.
        // Harmony emits assistant turns as
        //     <|channel|>analysis<|message|>...thinking...<|end|>
        //     <|start|>assistant<|channel|>final<|message|>...content...<|return|>
        // Without normalization the channel-message regex below strips both
        // boundaries entirely, leaving thinking and final content concatenated
        // with no separator — `ThinkingParser` then has no way to tell them
        // apart. Converting to explicit `<think>...</think>` tags lets the
        // parser extract reasoning_content correctly without any family-
        // specific knowledge in the parser itself.
        //
        // Strictly Harmony-only: the trigger string `<|channel|>analysis<|message|>`
        // is unique to gpt-oss / Harmony format. Other families (Qwen, Gemma,
        // DeepSeek, Bailing, Llama, etc.) never emit it.
        //
        // We only convert `<|channel|>final<|message|>` to `</think>` if a
        // preceding `<think>` exists in the same string — otherwise the model
        // skipped analysis and went straight to final, in which case we just
        // strip the boundary marker (no thinking content to close).
        if result.contains("<|channel|>analysis<|message|>") {
            result = result.replacingOccurrences(
                of: "<|channel|>analysis<|message|>",
                with: "<think>"
            )
        }
        if result.contains("<|channel|>final<|message|>") {
            if let openRange = result.range(of: "<think>"),
               let finalRange = result.range(of: "<|channel|>final<|message|>"),
               openRange.lowerBound < finalRange.lowerBound {
                result.replaceSubrange(finalRange, with: "</think>")
            } else {
                // No prior <think> — model skipped analysis. Just strip the
                // boundary; trailing final content stays as content.
                result = result.replacingOccurrences(
                    of: "<|channel|>final<|message|>",
                    with: ""
                )
            }
        }

        // First pass: remove remaining multi-token structures
        // (e.g. <|channel|>commentary<|message|>, <|start|>user<|message|>)
        // The analysis/final boundaries above are already converted; the regex
        // catches everything else.
        for regex in [channelMessageRegex, startMessageRegex] {
            let nsRange = NSRange(result.startIndex..., in: result)
            let matches = regex.matches(in: result, range: nsRange)
            for match in matches.reversed() {
                if let range = Range(match.range, in: result) {
                    result.replaceSubrange(range, with: "")
                }
            }
        }

        // Second pass: standard control token scrubbing
        let nsRange2 = NSRange(result.startIndex..., in: result)
        let matches = controlTokenRegex.matches(in: result, range: nsRange2)
        for match in matches.reversed() {
            if let range = Range(match.range, in: result) {
                let matched = String(result[range])
                let isThinkingMarker = thinkingMarkerWords.contains { matched.contains($0) }
                if !isThinkingMarker {
                    result.removeSubrange(range)
                }
            }
        }

        // Third pass: remove Harmony CHANNEL-type residue words that survive per-token
        // streaming scrub (`analysis` / `final` / `commentary`). Role names
        // (`user` / `assistant` / `system` / `developer`) are intentionally NOT
        // stripped here — they appear in ordinary Qwen thinking text ("the user
        // wants…"). FusedBatchScheduler drops role residues only when
        // `previousTokenWasControl` (true Harmony scaffolding).
        let channelResidue: Set<String> = ["analysis", "final", "commentary"]
        let trimmed = result.trimmingCharacters(in: .whitespaces)
        if channelResidue.contains(trimmed) {
            return ""
        }
        for word in channelResidue {
            if trimmed.hasPrefix(word) {
                let afterWord = trimmed.dropFirst(word.count)
                // Only strip if followed by uppercase (sentence start) or end of string.
                if afterWord.isEmpty || afterWord.first?.isUppercase == true {
                    result = String(afterWord)
                }
            }
        }

        return result
    }

    /// Filter a streaming chunk for control tokens. Returns (cleanText, shouldStop).
    /// Handles both full matches and partial matches (where TurnStopProcessor
    /// forces EOS mid-token, leaving e.g. "<|turn" without the closing ">").
    /// Detects the current Harmony channel from accumulated raw text.
    /// Scans for the latest `<|channel|>TYPE<|message|>` pattern and returns the channel type.
    /// Returns nil if no channel marker is found or if the model is not Harmony.
    private static let harmonyChannelRegex: NSRegularExpression = {
        try! NSRegularExpression(pattern: "<\\|channel\\|>(\\w+)<\\|message\\|>")
    }()

    static func detectHarmonyChannel(in accumulatedText: String) -> String? {
        let nsRange = NSRange(accumulatedText.startIndex..., in: accumulatedText)
        let matches = harmonyChannelRegex.matches(in: accumulatedText, range: nsRange)
        guard let lastMatch = matches.last else { return nil }
        guard let range = Range(lastMatch.range(at: 1), in: accumulatedText) else { return nil }
        return String(accumulatedText[range])
    }

    static func filterControlInChunk(
        _ text: String,
        accumulated: inout String,
        yieldedCount: inout Int,
        patterns: [String]
    ) -> (String, Bool) {
        accumulated += text
        let totalLen = accumulated.count
        let maxLen = patterns.map(\.count).max() ?? 0

        // 1. Full control token match — trim and stop. Only the tail window
        // needs scanning: every earlier call already searched the whole
        // accumulated text and found no match, so any NEW match must include
        // at least one character of this chunk, i.e. start no earlier than
        // maxLen before the chunk began. Scanning the full accumulated text
        // per chunk was O(tokens² × patterns) — a Flint session stream with
        // ~150 control patterns burned minutes of CPU at 100% here.
        // Every match or partial match starts with some pattern's first
        // character; plain text chunks contain none and skip both scans.
        let firstChars = Set(patterns.compactMap(\.first))
        let windowLen = min(totalLen, maxLen + text.count)
        let window = accumulated.suffix(windowLen)
        let windowHasCandidate = window.contains { firstChars.contains($0) }
        for pattern in patterns where windowHasCandidate {
            if let range = window.range(of: pattern) {
                let safeEnd = accumulated.distance(from: accumulated.startIndex, to: range.lowerBound)
                let cleanText: String
                if safeEnd > yieldedCount {
                    cleanText = String(accumulated.dropFirst(yieldedCount).prefix(safeEnd - yieldedCount))
                } else {
                    cleanText = ""
                }
                yieldedCount = totalLen
                return (cleanText, true)
            }
        }

        // 2. Partial prefix check — if tail could be start of a control token, buffer it
        let checkLen = min(totalLen, maxLen)
        var safeEnd = totalLen
        if checkLen > 0, windowHasCandidate {
            var suffixStart = accumulated.endIndex
            for i in 1...checkLen {
                suffixStart = accumulated.index(before: suffixStart)
                guard firstChars.contains(accumulated[suffixStart]) else { continue }
                let suffix = accumulated[suffixStart...]
                for pattern in patterns {
                    if pattern.hasPrefix(suffix) {
                        safeEnd = min(safeEnd, totalLen - i)
                    }
                }
            }
        }

        // Yield safe portion (everything before the potential control token prefix)
        if safeEnd > yieldedCount {
            let cleanText = String(accumulated.dropFirst(yieldedCount).prefix(safeEnd - yieldedCount))
            yieldedCount = safeEnd
            return (cleanText, false)
        }
        return ("", false)
    }

    public func generate(_ request: InferenceRequest) async throws -> InferenceResult {
        await MLXGPUExecutor.shared.resumeOnPinnedThread()
        // Dispatch to specialized paths based on request fields
        if let sessionId = request.sessionId,
           !Self.sessionClientHoldsHistory(
               request, family: getContainer(for: request.model)?.identifier.family ?? .qwen) {
            return try await generateWithSession(request, sessionId: sessionId)
        }
        if request.jsonSchemaDef != nil || request.responseFormat == .jsonObject ||
            request.regexPattern != nil || request.gbnfGrammar != nil {
            return try await generateWithProcessor(request)
        }

        guard let container = getContainer(for: request.model) else {
            throw NovaMLXError.modelNotFound(request.model)
        }
        guard let mlxContainer = container.mlxContainer else {
            throw NovaMLXError.inferenceFailed("Model not loaded")
        }

        lock.withLock { activeCount += 1 }
        defer { lock.withLock { activeCount -= 1 } }

        let startTime = Date()

        let hasImages = request.messages.contains { msg in
            guard let imgs = msg.images, !imgs.isEmpty else { return false }
            return true
        }

        let userInput = try await buildUserInput(request: request, hasImages: hasImages)
        var input: LMInput
        do {
            input = try await mlxContainer.prepare(input: userInput)
        } catch {
            let desc = error.localizedDescription
            if desc.contains("chat template") {
                // VLM models can't use plain text fallback — their forward pass expects image embeddings
                if container.config.modelType == .vlm {
                    NovaMLXLog.error("[generate] \(request.model): VLM model has no chat template — cannot process request")
                    throw NovaMLXError.inferenceFailed("Model '\(request.model)' does not have a chat template and is not compatible with text-only requests.")
                }
                // LLM models: fall back to plain text encoding.
                // When every non-empty message has its role special in the
                // vocabulary, encode each region on its own and place the role
                // marker as one id. A missing marker keeps the one-shot join,
                // so those token ids do not change. `prepare` stays the path
                // for templated prompts.
                NovaMLXLog.warning("[generate] \(request.model): no chat template — falling back to plain text encoding")
                let tokenizer = await mlxContainer.tokenizer
                let pairs = request.messages.compactMap { message -> (role: String, content: String)? in
                    guard let content = message.content, !content.isEmpty else { return nil }
                    return (message.role.rawValue, content)
                }
                let tokens: [Int]
                if let segments = RecipePrompt.segments(messages: pairs, specialID: { tokenizer.convertTokenToId($0) }),
                   !segments.isEmpty,
                   case .success(let encoded) = SegmentedPromptEncoder.encode(
                       segments,
                       plainEncode: { tokenizer.encode(text: $0) },
                       specialID: { tokenizer.convertTokenToId($0) }
                   )
                {
                    tokens = encoded
                    NovaMLXLog.info("[Recipe] segmented encode segments=\(segments.count) tokens=\(tokens.count)")
                } else {
                    let plainText = request.messages.compactMap { $0.content }.joined(separator: "\n\n")
                    tokens = tokenizer.encode(text: plainText)
                }
                input = LMInput(tokens: MLXArray(tokens))
            } else {
                throw error
            }
        }

        let promptTokenCount = input.text.tokens.size
        NovaMLXLog.info("[Engine] Encoded \(promptTokenCount) tokens via chat template")
        NovaMLXLog.request(request.id.uuidString.prefix(8).description, "Starting generation for \(request.model)")

        let maxTokens = try outputTokenBudget(
            request: request, config: container.config, promptTokens: Int(promptTokenCount))

        // Context window check with accurate token count (after chat template)
        let genSettings = settingsProvider?(request.model)
        let genContextLength = genSettings?.maxContextWindow ?? container.config.contextLength
        if Int(promptTokenCount) + maxTokens > genContextLength {
            throw NovaMLXError.contextWindowExceeded(
                promptTokens: Int(promptTokenCount), maxTokens: maxTokens, contextLength: genContextLength
            )
        }

        try await preflightCheck(modelId: request.model, promptTokens: Int(promptTokenCount), maxTokens: maxTokens)

        let parameters = buildGenerateParameters(
            request: request, config: container.config, settings: settingsProvider?(request.model),
            outputBudget: maxTokens)

        // Fetch model early so we can probe cache type for RotatingKVCache.
        // Build processor (repetition penalty only)
        let baseProcessor = parameters.processor()
        let model = await mlxContainer.perform { context in SendableBox(context.model) }
        let mlxTokenizer = await mlxContainer.tokenizer
        let modelConfig = await mlxContainer.configuration

        // Probe model cache type. If any layer is RotatingKVCache (sliding window),
        // prefix cache is incompatible — skip fetch to avoid wasted SSD I/O.
        // usesRotatingKV sees through decode wrappers so a proxy cannot turn this off.
        let isVLM = container.config.modelType == .vlm
        let probeCache = try model.value.newCache(parameters: parameters)
        let modelUsesRotating = CacheBlockExtractor.usesRotatingKV(probeCache)

        // Report live activity so the status panel shows this non-streaming
        // LLM/VLM request is in progress (model name + kind).
        let genKind: InferenceKind = isVLM ? .vlm : .llm
        metricsStore.reportActivity(model: request.model, kind: genKind, speed: 0, unit: "tok/s")
        defer { metricsStore.clearActivity(forModel: request.model) }

        // Capture prompt tokens for prefix cache storage + loading.
        // Skip for VLM and RotatingKVCache. Hybrid (GDN) models participate
        // RAM-only: the fixed conv/recurrent state is block-shared (COW), but
        // the durable tier is skipped — per-block serialization of that state
        // is what killed workers before.
        let isHybridPrefixModel = container.config.hasLinearAttention
        // A capacity-backed RotatingKVCache only becomes unsafe once the
        // prompt + generation budget can wrap the ring; below that it holds
        // the full history and slices like full attention. Flint's bounded
        // window always wraps.
        let rotatingCapacity = CacheBlockExtractor.smallestRotatingCapacity(probeCache)
        let rotatingPrefixSafe =
            !modelUsesRotating
            || (rotatingCapacity != Int.max
                && rotatingCapacity >= promptTokenCount + (request.maxTokens ?? 0) + 64)
        // Hybrid prefix caching is OFF until the recurrent-state snapshot is
        // taken at a prefill boundary. The post-generation snapshot stored
        // today includes the generated tokens' state updates, so a restored
        // GDN state runs ahead of the cached KV prefix and corrupts output
        // (verified: cached-path generations degrade to word salad). The KV
        // block slicing itself is correct — TTFT dropped 53% on hits — so the
        // remaining work is a promptLen-anchored snapshot, not the pipeline.
        let hybridPrefixEnabled =
            ProcessInfo.processInfo.environment["NOVA_HYBRID_PREFIX_CACHE"] != "0"
        let allPromptTokens: [Int]?
        let prefixResult: PrefixCacheManager.PrefixResult?
        if !isVLM, rotatingPrefixSafe,
            (!isHybridPrefixModel || hybridPrefixEnabled),
           let _ = getOrCreatePrefixCacheManager(modelId: request.model, ramOnly: isHybridPrefixModel),
           promptTokenCount > 0 {
            let tokens = input.text.tokens.asArray(Int32.self).map { Int($0) }
            allPromptTokens = tokens
            prefixResult = getOrCreatePrefixCacheManager(modelId: request.model, ramOnly: isHybridPrefixModel)?
                .fetchPrefix(tokenIds: tokens, requireAnchor: isHybridPrefixModel)
        } else {
            allPromptTokens = nil
            prefixResult = nil
        }

        let processor = composeWithTurnStop(
            baseProcessor: baseProcessor,
            modelId: request.model,
            container: container,
            tokenizer: container.tokenizer ?? Tokenizer(encode: { _ in [] }, decode: { _ in "" }, eosToken: nil, eosTokenId: nil),
            modelConfig: modelConfig,
            request: request,
            parameters: parameters
        )

        let sampler = parameters.sampler()

        // Build effective input and cache — use prefix cache hit if valid
        var effectiveInput = input
        var kvCache: [KVCache]
        if let result = prefixResult, result.cachedTokenCount > 0, let restored = result.cache {
            let freshCaches = try model.value.newCache(parameters: parameters)
            var cacheValid = restored.count == freshCaches.count
            // Validate: layer types must match, KV cache states must be 4D with 2 arrays
            if cacheValid {
                for i in 0..<restored.count {
                    let restoredType = String(describing: type(of: restored[i]))
                    let freshType = String(describing: type(of: freshCaches[i]))
                    guard restoredType == freshType else {
                        NovaMLXLog.warning("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache: L\(i) type mismatch (\(restoredType) vs \(freshType))")
                        cacheValid = false
                        break
                    }
                    let isKV = restored[i] is KVCacheSimple
                        || restored[i] is RotatingKVCache
                        || restored[i] is ChunkedKVCache
                        || restored[i] is QuantizedKVCache
                    if isKV {
                        // KV caches: must have exactly 2 state arrays (keys, values), both 4D
                        let state = restored[i].state
                        guard state.count == 2 else {
                            NovaMLXLog.warning("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache: L\(i) KV state count=\(state.count), expected 2")
                            cacheValid = false
                            break
                        }
                        for j in 0..<2 {
                            guard state[j].ndim == 4 else {
                                NovaMLXLog.warning("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache: L\(i).S\(j) ndim=\(state[j].ndim), expected 4")
                                cacheValid = false
                                break
                            }
                        }
                    }
                    // Fixed-size caches (MambaCache, etc.): type match is sufficient
                    if !cacheValid { break }
                }
            }

            if cacheValid {
                let cachedTokenCount = result.cachedTokenCount
                // Rotating rings are safe while the cached prefix plus the
                // remaining prompt plus generation stays under ring capacity —
                // before wrapping the ring holds the full history.
                let restoredCapacity = CacheBlockExtractor.smallestRotatingCapacity(restored)
                let rotatingRestoredSafe = restoredCapacity == Int.max
                    || restoredCapacity >= cachedTokenCount + result.remainingTokenIds.count
                        + (request.maxTokens ?? 0) + 64
                if !rotatingRestoredSafe {
                    NovaMLXLog.info("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache: rotating ring too small for prompt budget — skipping")
                    kvCache = try model.value.newCache(parameters: parameters)
                } else {
                    for layer in restored {
                        if let kv = layer as? BaseKVCache { kv.offset = cachedTokenCount }
                    }
                    NovaMLXLog.info("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache HIT: \(cachedTokenCount) cached, \(result.remainingTokenIds.count) remaining")
                    let remainingTokens = MLXArray(result.remainingTokenIds.map { Int32($0) })
                    effectiveInput = LMInput(text: .init(tokens: remainingTokens))
                    kvCache = restored
                }
            } else {
                NovaMLXLog.warning("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache: validation failed — using fresh cache")
                kvCache = try model.value.newCache(parameters: parameters)
            }
        } else {
            kvCache = try model.value.newCache(parameters: parameters)
        }
        let kvCacheBox = MutableSendableBox<[KVCache]?>(kvCache)
        let speculationMeter = SpeculationMeter()
        var adaptiveVerifyKey: String?
        defer { finishAdaptiveVerifyRequest(key: adaptiveVerifyKey) }
        var decodeTokensPerSecond: Double?

        // Try creating iterator with restored cache; fall back to fresh on error
        let iterator: any TokenIteratorProtocol
        if let draftModelId = request.draftModel,
           DSparkDrafterStore.isLoadableDSparkDraft(modelId: draftModelId)
        {
            // DSpark drafters ship no tokenizer, so they never enter the model pool —
            // DSparkDrafterStore lazy-loads them and DSparkTokenIterator drives them.
            let tag = String(request.id.uuidString.prefix(8))
            do {
                if Int(promptTokenCount) <= ResourceLimits.dflashMaxPromptTokens,
                   let target = model.value as? any DFlashTarget
                {
                    let drafter = try DSparkDrafterStore.shared.drafter(
                        for: NovaMLXPaths.directory(forModelId: draftModelId))
                    let verifyConfig = adaptiveVerifyConfig(for: request)
                    let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                        target: request.model, draft: draftModelId)
                    beginAdaptiveVerifyRequest(key: calibrationKey)
                    var dsparkIterator = try DSparkTokenIterator(
                        input: effectiveInput,
                        target: target,
                        drafter: drafter,
                        mainCache: kvCache,
                        parameters: parameters,
                        processor: processor,
                        verifyConfig: verifyConfig,
                        calibrationKey: calibrationKey
                    )
                    adaptiveVerifyKey = calibrationKey
                    dsparkIterator.onSpeculationRound = { round in
                        speculationMeter.record(proposed: round.proposed, accepted: round.accepted)
                        guard round.cap > 0 else { return }
                        NovaMLXLog.info("[DSpark:\(tag)] \(round.trace)")
                    }
                    iterator = dsparkIterator
                    NovaMLXLog.info(
                        "[GENERATE:\(tag)] DSpark draft=\(draftModelId) block=\(drafter.config.blockSize) kdraft=\(drafter.kdraft) verify=\(verifyConfig.summary) \(AdaptiveVerifyCalibrator.shared.summary(for: calibrationKey))"
                    )
                } else {
                    NovaMLXLog.info(
                        "[GENERATE:\(tag)] Skipping DSpark — prompt \(promptTokenCount) > \(ResourceLimits.dflashMaxPromptTokens) tok or target lacks hidden-state taps"
                    )
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            } catch {
                NovaMLXLog.warning("[GENERATE:\(tag)] DSparkTokenIterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                do {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } catch {
                    NovaMLXLog.error("[GENERATE:\(tag)] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                    let freshCache = try model.value.newCache(parameters: parameters)
                    kvCacheBox.value = freshCache
                    iterator = try TokenIterator(
                        input: input, model: model.value,
                        cache: freshCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            }
        } else if let draftModelId = request.draftModel,
                  NovaMLXEngine.isDFlashDraftConfig(at: NovaMLXPaths.directory(forModelId: draftModelId))
        {
            // DFlash checkpoints are not chat models. Load the drafter from disk
            // even when the pool would have built a Qwen3Model from the same files.
            let tag = String(request.id.uuidString.prefix(8))
            do {
                let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                    target: request.model, draft: draftModelId)
                beginAdaptiveVerifyRequest(key: calibrationKey)
                if var dflashIterator = try openDFlashIterator(
                    model: model.value,
                    draftModelId: draftModelId,
                    input: effectiveInput,
                    cache: kvCache,
                    parameters: parameters,
                    processor: processor,
                    promptTokenCount: Int(promptTokenCount),
                    logTag: "GENERATE:\(tag)",
                    verifyConfig: adaptiveVerifyConfig(for: request),
                    calibrationKey: calibrationKey
                ) {
                    adaptiveVerifyKey = calibrationKey
                    dflashIterator.onSpeculationRound = { round in
                        speculationMeter.record(proposed: round.proposed, accepted: round.accepted)
                        let profile = ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PROFILE"] == "1"
                        guard round.cap > 0 || profile else { return }
                        NovaMLXLog.info("[DFlash:\(tag)] \(round.trace)")
                    }
                    iterator = dflashIterator
                } else {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            } catch {
                NovaMLXLog.warning("[GENERATE:\(tag)] DFlashTokenIterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                do {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } catch {
                    NovaMLXLog.error("[GENERATE:\(tag)] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                    let freshCache = try model.value.newCache(parameters: parameters)
                    kvCacheBox.value = freshCache
                    iterator = try TokenIterator(
                        input: input, model: model.value,
                        cache: freshCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            }
        } else if let draftModelId = request.draftModel,
                  NovaMLXEngine.isMtpDraftConfig(at: NovaMLXPaths.directory(forModelId: draftModelId))
        {
            let tag = String(request.id.uuidString.prefix(8))
            do {
                if let mtpIterator = try await openQwenMtpIterator(
                    model: model.value,
                    draftModelId: draftModelId,
                    input: effectiveInput,
                    cache: kvCache,
                    parameters: parameters,
                    processor: processor,
                    numDraftTokens: request.numDraftTokens,
                    logTag: "GENERATE:\(tag)"
                ) {
                    iterator = mtpIterator
                } else {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            } catch {
                NovaMLXLog.warning("[GENERATE:\(tag)] Qwen MTP verify failed: \(error.localizedDescription) — serial decode")
                do {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } catch {
                    NovaMLXLog.error("[GENERATE:\(tag)] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                    let freshCache = try model.value.newCache(parameters: parameters)
                    kvCacheBox.value = freshCache
                    iterator = try TokenIterator(
                        input: input, model: model.value,
                        cache: freshCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            }
        } else if let draftModelId = request.draftModel,
           let draftContainer = getContainer(for: draftModelId),
           let draftMlxContainer = draftContainer.mlxContainer {
            // Speculative decoding with a draft model
            let draftModel = await draftMlxContainer.perform { context in SendableBox(context.model) }
            var draftParams = parameters
            draftParams.kvBits = nil  // No quantized KV for draft
            let draftCache = try draftModel.value.newCache(parameters: draftParams)
            let numDraft = request.numDraftTokens ?? 4

            do {
                let tag = String(request.id.uuidString.prefix(8))
                let dflashDrafter = dflashDrafterReady(draftModel.value, draftModelId: draftModelId)
                let dflashCanTap = model.value is any DFlashTarget
                    || DFlashHooks.make(model: model.value) != nil
                if parameters.temperature <= 0,
                   Int(promptTokenCount) <= ResourceLimits.dflashMaxPromptTokens,
                   let drafter = dflashDrafter, drafter.hasSpeculativeWeights, dflashCanTap
                {
                    let verifyConfig = adaptiveVerifyConfig(for: request)
                    let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                        target: request.model, draft: draftModelId)
                    beginAdaptiveVerifyRequest(key: calibrationKey)
                    var dflashIterator = try DFlashTokenIterator(
                        input: effectiveInput,
                        model: model.value,
                        drafter: drafter,
                        mainCache: kvCache,
                        parameters: parameters,
                        processor: processor,
                        verifyConfig: verifyConfig,
                        calibrationKey: calibrationKey
                    )
                    adaptiveVerifyKey = calibrationKey
                    dflashIterator.onSpeculationRound = { round in
                        speculationMeter.record(proposed: round.proposed, accepted: round.accepted)
                        let profile = ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PROFILE"] == "1"
                        guard round.cap > 0 || profile else { return }
                        NovaMLXLog.info("[DFlash:\(tag)] \(round.trace)")
                    }
                    iterator = dflashIterator
                    NovaMLXLog.info(
                        "[GENERATE:\(tag)] DFlash2 path selector draft=\(draftModelId) block=\(drafter.config.blockSize) verify=\(verifyConfig.summary) \(AdaptiveVerifyCalibrator.shared.summary(for: calibrationKey))"
                    )
                } else if dflashDrafter != nil {
                    if parameters.temperature > 0 {
                        NovaMLXLog.info(
                            "[GENERATE:\(tag)] DFlash2 '\(draftModelId)' idle — temperature \(parameters.temperature) > 0; one-token decode"
                        )
                    } else if dflashDrafter?.hasSpeculativeWeights != true {
                        NovaMLXLog.info(
                            "[GENERATE:\(tag)] DFlash2 '\(draftModelId)' has no path-selector weights — plain decode"
                        )
                    } else if !dflashCanTap {
                        NovaMLXLog.info(
                            "[GENERATE:\(tag)] DFlash2 '\(draftModelId)' target has no hidden-state taps — plain decode"
                        )
                    } else {
                        NovaMLXLog.info(
                            "[GENERATE:\(tag)] Skipping DFlash2 — prompt \(promptTokenCount) > \(ResourceLimits.dflashMaxPromptTokens) tok"
                        )
                    }
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } else if MtpVerifyRouting.route(
                    draftIsQwenMtpConfig: false,
                    temperature: parameters.temperature,
                    nativeHeadMatched: Self.isMtpTargetModel(model.value) && Self.mtpHeadBlock(draftModel.value) >= 2
                ) == .nativeStubDisabled {
                    logNativeMtpStubDisabled(tag: "GENERATE:\(String(request.id.uuidString.prefix(8)))")
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } else {
                    let specIterator = try SpeculativeTokenIterator(
                        input: effectiveInput,
                        mainModel: model.value,
                        draftModel: draftModel.value,
                        mainCache: kvCache,
                        draftCache: draftCache,
                        parameters: parameters,
                        numDraftTokens: numDraft
                    )
                    NovaMLXLog.info("[GENERATE:\(request.id.uuidString.prefix(8))] Speculative decoding: draft=\(draftModelId), numDraft=\(numDraft)")
                    iterator = specIterator
                }
            } catch {
                NovaMLXLog.warning("[GENERATE:\(request.id.uuidString.prefix(8))] SpeculativeTokenIterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                do {
                    iterator = try TokenIterator(
                        input: effectiveInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                } catch {
                    NovaMLXLog.error("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                    let freshCache = try model.value.newCache(parameters: parameters)
                    kvCacheBox.value = freshCache
                    iterator = try TokenIterator(
                        input: input, model: model.value,
                        cache: freshCache,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )
                }
            }
        } else {
            // CRITICAL: TokenIterator.init runs model.prepare (full prefill + first token
            // sampling). For VLM models and any model using compiled MLX functions, this
            // MUST happen inside mlxContainer.perform to ensure correct lazy evaluation.
            // Running outside perform produces NaN/Inf logits (see FusedBatchScheduler
            // prefillSequence for the same pattern).
            if isVLM {
                // VLM models require ALL model forward passes inside mlxContainer.perform.
                // Run the entire generation loop (prefill + decode) inside perform,
                // collect all token IDs, then build the response outside.
                let tokenIds = effectiveInput.text.tokens.asArray(Int32.self)
                let reqTag = request.id.uuidString.prefix(8)

                // Build EOS token set — §2.9: defensive family-canonical injection.
                let stopTokenIds: Set<Int> = {
                    var ids = Self.defensiveEosTokenIds(for: modelConfig, container: container)
                    if let eosId = container.tokenizer?.eosTokenId { ids.insert(eosId) }
                    return ids
                }()
                let stopIdsBox = SetBox(stopTokenIds)
                let unknownTokenId = mlxTokenizer.unknownTokenId
                let layoutOCR = model.value is UnlimitedOCR

                // Box the LMInput image/video payload for @Sendable closure capture.
                // LMInput itself is not Sendable, but MLXArray and THW are, so we extract
                // the pixel data and reconstruct LMInput inside the closure. This is needed
                // because model.prepare() reads the merged image pixels from LMInput.image.
                // The `do` ends those boxes before detokenize so a 100-page PDF is not
                // still resident while the reply is encoded.
                let vlmGeneratedIds: [Int]
                let vlmLogitStats: String
                do {
                let prefillImage = effectiveInput.image
                let prefillVideo = effectiveInput.video
                let prefillTextTokens = effectiveInput.text.tokens
                let imageBox = SendableBox<LMInput.ProcessedImage?>(prefillImage)
                let videoBox = SendableBox<LMInput.ProcessedVideo?>(prefillVideo)
                let promptTokensBox = SendableBox<MLXArray>(prefillTextTokens)

                // Wrap non-Sendable values for capture in @Sendable closure
                let cacheBox = MutableSendableBox<[KVCache]?>(kvCache)
                let samplerBox = SamplerBox(sampler)
                // VLM path runs entirely inside `mlxContainer.perform`, so we must
                // thread the LogitProcessor chain (penalty + TurnStopProcessor +
                // hallucination patterns) through manually — TokenIterator is not
                // used here. Without this, multi-token hallucination patterns
                // (e.g. "\nuser\n" turn-impersonation) and repetition penalty are
                // silently bypassed for VLM models. See VLM streaming path for the
                // mirror fix.
                let processorBox = ProcessorBox(processor)
                let mtpBlock = Self.mtpHeadBlock(model.value)
                // Ling's head has a real verifying iterator (openDecodeIterator); the
                // stub warning is for native heads without one.
                if mtpBlock >= 2, Self.isMtpTargetModel(model.value), !(model.value is BailingMoeV3Model) {
                    if request.useNativeMtp == false {
                        NovaMLXLog.info("[GENERATE:\(reqTag)] native MTP disabled by setting/request")
                    } else if MtpVerifyRouting.route(
                        draftIsQwenMtpConfig: false,
                        temperature: parameters.temperature,
                        nativeHeadMatched: true
                    ) == .nativeStubDisabled {
                        logNativeMtpStubDisabled(tag: "GENERATE:\(reqTag)")
                    }
                }

                let genResult = try await mlxContainer.perform { context in
                    let modelObj = context.model
                    let caches = cacheBox.value!

                    // Prefill
                    // VLM prefill MUST use model.prepare() (not callAsFunction) so that
                    // image features are merged into the token embeddings via
                    // mergeInputIdsWithImageFeatures. Calling callAsFunction would run the
                    // language model on raw <|image_pad|> token IDs, producing garbage logits
                    // that immediately collapse to EOS (token 151645) — the model "sees" only
                    // placeholder tokens and has no visual information.
                    let inputTokens = MLXArray(tokenIds.map { Int32($0) }).reshaped(1, tokenIds.count)
                    let vlmInput = LMInput(
                        text: .init(tokens: promptTokensBox.value),
                        image: imageBox.value,
                        video: videoBox.value)
                    let prepareResult = try modelObj.prepare(
                        vlmInput, cache: caches, state: nil, prefill: .init())
                    let logits: MLXArray
                    switch prepareResult {
                    case .logits(let output):
                        logits = output.logits
                    case .tokens(let remainingText):
                        logits = modelObj(remainingText.tokens.reshaped(1, remainingText.tokens.size), cache: caches)
                    }
                    eval(logits)
                    eval(caches)

                    // Initialize processor with the prompt — needed for
                    // repetition-penalty token history and TurnStopProcessor state.
                    processorBox.value?.prompt(inputTokens)

                    // Sample first token (after running through processor chain)
                    let rawFirst = logits[0..., -1, 0...]
                    let logitsToSample = processorBox.value?.process(logits: rawFirst) ?? rawFirst
                    let maxLogit = logitsToSample.asType(.float32).max().item(Float.self)
                    let stats = "max=\(String(format: "%.2f", maxLogit))"
                    var currentToken = samplerBox.value.sample(logits: logitsToSample)
                    eval(currentToken)
                    processorBox.value?.didSample(token: currentToken)

                    var generatedIds: [Int] = []
                    let tid = currentToken.item(Int.self)
                    NovaMLXLog.info("[VLM] firstToken=\(tid) promptTokens=\(tokenIds.count)")
                    let unknownStops = !layoutOCR && tid == unknownTokenId
                    if unknownStops || stopIdsBox.value.contains(tid) {
                        NovaMLXLog.warning("[VLM] first token \(tid) is stop token — returning empty (promptTokens=\(tokenIds.count))")
                        return SendableBox(([Int](), stats, caches as [KVCache]))
                    }
                    generatedIds.append(tid)

                    // Decode loop — reshape token to (1,1) like TokenIterator.next() does
                    var count = 1
                    while count < maxTokens {
                        let stepInput = currentToken.reshaped(1, 1)
                        let stepLogits = modelObj(stepInput, cache: caches)
                        eval(stepLogits)
                        let rawStep = stepLogits[0..., -1, 0...]
                        var processedLogits = processorBox.value?.process(logits: rawStep) ?? rawStep
                        if layoutOCR {
                            processedLogits = Self.banRepeatedNGrams(
                                processedLogits, generated: generatedIds, eos: stopIdsBox.value)
                        }
                        let sampled = samplerBox.value.sample(logits: processedLogits)
                        eval(sampled)
                        processorBox.value?.didSample(token: sampled)
                        let tokenId = sampled.item(Int.self)
                        let unknownStops = !layoutOCR && tokenId == unknownTokenId
                        if unknownStops || stopIdsBox.value.contains(tokenId) {
                            if count < 3 {
                                NovaMLXLog.warning("[VLM] early stop at token=\(tokenId) after \(count) steps (promptTokens=\(tokenIds.count))")
                            }
                            break
                        }
                        generatedIds.append(tokenId)
                        currentToken = sampled
                        count += 1
                    }

                    return SendableBox((generatedIds, stats, caches as [KVCache]))
                }

                let unpacked = genResult.value
                vlmGeneratedIds = unpacked.0
                vlmLogitStats = unpacked.1
                NovaMLXLog.info("[Prefill:\(reqTag)] VLM — \(tokenIds.count) prompt, \(vlmGeneratedIds.count) generated, logits=[\(vlmLogitStats)]")
                }

                // Detokenize while the caches and page images are still alive.
                // A concurrent clearCache here deadlocks the tokenizer and the
                // result line is never written.
                let decodedText = mlxTokenizer.decode(tokenIds: vlmGeneratedIds)
                let cleanText = layoutOCR ? decodedText : Self.scrubControlTokens(decodedText)
                NovaMLXLog.info("[Prefill:\(reqTag)] VLM detokenized \(cleanText.utf8.count) bytes")

                let elapsed = Date().timeIntervalSince(startTime)
                let tps = vlmGeneratedIds.count > 0 ? Double(vlmGeneratedIds.count) / elapsed : 0

                lock.withLock {
                    totalRequests += 1
                    totalTokensGenerated += UInt64(vlmGeneratedIds.count)
                    totalInferenceTime += elapsed
                }

                // Keep the GPU objects alive across this return so the worker
                // can write the result line first. `reapVLMWorkingSets` drops
                // them after that write.
                VLMDeferredRelease.stash(VLMWorkingSetRetirement(
                    caches: kvCache,
                    boxed: kvCacheBox.value,
                    imageInput: input
                ))
                kvCache = []
                kvCacheBox.value = nil
                input = LMInput(tokens: MLXArray([Int32(0)]))
                effectiveInput = input

                return InferenceResult(
                    id: request.id,
                    model: request.model,
                    text: cleanText,
                    tokensPerSecond: tps,
                    promptTokens: Int(promptTokenCount),
                    completionTokens: vlmGeneratedIds.count,
                    finishReason: vlmGeneratedIds.count >= maxTokens ? .length : .stop
                )
            } else {
                do {
                    if MtpVerifyRouting.route(
                        draftIsQwenMtpConfig: false,
                        temperature: parameters.temperature,
                        nativeHeadMatched: request.useNativeMtp != false
                            && !Qwen4MtpRouting.isQwen4(model.value) && Self.isMtpTargetModel(model.value) && !(model.value is BailingMoeV3Model)
                            && Self.mtpHeadBlock(model.value) >= 2
                    ) == .nativeStubDisabled {
                        logNativeMtpStubDisabled(tag: "GENERATE:\(String(request.id.uuidString.prefix(8)))")
                    }
                    let glmInput = await glmReboundInput(
                        effectiveInput, family: container.identifier.family, mlxContainer: mlxContainer)
                    iterator = try Self.openDecodeIterator(
                        input: glmInput, model: model.value,
                        cache: kvCache,
                        processor: processor, sampler: sampler,
                        parameters: parameters, maxTokens: maxTokens,
                        request: request,
                        stopIds: Self.chatStopIds(modelConfig: modelConfig, container: container))
                } catch {
                    NovaMLXLog.error("[GENERATE:\(request.id.uuidString.prefix(8))] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                    let freshCache = try model.value.newCache(parameters: parameters)
                    kvCacheBox.value = freshCache
                    iterator = try Self.openDecodeIterator(
                        input: input, model: model.value,
                        cache: freshCache,
                        processor: processor, sampler: sampler,
                        parameters: parameters, maxTokens: maxTokens,
                        request: request,
                        stopIds: Self.chatStopIds(modelConfig: modelConfig, container: container))
                }
            }
        }

        // Hybrid prefix anchor: prefill-boundary recurrent states (COW refs
        // stay at promptLen while generation replaces the live slots).
        var hybridAnchorStates: [[MLXArray]] = []
        if isHybridPrefixModel, hybridPrefixEnabled {
            hybridAnchorStates = CacheBlockExtractor.snapshotFixedStates(kvCache)
        }

        let bytesPerToken = container.kvMemoryOverride ?? container.config.kvMemoryBytesPerToken ?? 262_144
        let ticket = createGenerationTicket(promptTokens: Int(promptTokenCount), maxTokens: maxTokens, bytesPerToken: bytesPerToken)

        let (stream, _) = generateTask(
            promptTokenCount: promptTokenCount,
            modelConfiguration: modelConfig,
            tokenizer: mlxTokenizer,
            iterator: iterator,
            wiredMemoryTicket: ticket
        )

        var generatedText = ""
        var completionTokens = 0
        var finishReason: FinishReason = .stop
        var genStopReason: String = "none"
        var collectedToolCalls: [ToolCallResult] = []

        var loggedFirstToken = false
        for await generation in stream {
            switch generation {
            case .chunk(let text):
                if !loggedFirstToken {
                    loggedFirstToken = true
                    // Prefill + first decode step. A cold first request after idle
                    // can spend minutes here re-reading weight pages the OS evicted
                    // (unwired model); this line makes that visible per request.
                    let ttft = Date().timeIntervalSince(startTime)
                    NovaMLXLog.info(
                        "[Engine] first token after \(String(format: "%.2f", ttft))s "
                            + "(prompt \(promptTokenCount) tok) [\(request.model)] "
                            + "wired=\(container.wiredReservationTicket != nil) "
                            + "mlxActive=\(Memory.activeMemory / 1_048_576)MB"
                    )
                }
                generatedText += text
                completionTokens += 1
            case .info(let info):
                completionTokens = info.generationTokenCount
                genStopReason = String(describing: info.stopReason)
                if case .length = info.stopReason { finishReason = .length }
                decodeTokensPerSecond = info.tokensPerSecond
                logGlmChatDecode(
                    container: container,
                    model: model.value,
                    promptTokens: Int(promptTokenCount),
                    generationTokens: info.generationTokenCount,
                    tokensPerSecond: info.tokensPerSecond)
                logQwenMtpCompletion(info, tag: String(request.id.uuidString.prefix(8)))
                        NovaMLXLog.debug("[GENERATE:\(request.id.uuidString.prefix(8))] Info: tokens=\(info.generationTokenCount), stopReason=\(genStopReason), tps=\(String(format: "%.1f", info.tokensPerSecond))")
            case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                collectedToolCalls.append(tcResult)
                finishReason = .toolCalls
            case .rejectedToolCall:
                break
            }
        }

        NovaMLXLog.debug("[GENERATE:\(request.id.uuidString.prefix(8))] Done: completionTokens=\(completionTokens), stopReason=\(genStopReason)")

        // Store KV cache in prefix cache for future requests with same prompt prefix
        if let tokenArray = allPromptTokens,
           let prefixCache = getOrCreatePrefixCacheManager(
               modelId: request.model, ramOnly: isHybridPrefixModel),
           let kvCache = kvCacheBox.value {
            if isHybridPrefixModel {
                prefixCache.storeAnchoredCache(
                    tokenIds: tokenArray, cache: kvCache,
                    fixedStateAnchor: hybridAnchorStates)
            } else {
                prefixCache.storeCache(tokenIds: tokenArray, cache: kvCache)
            }
        }

        deferredClearCache()

        let elapsed = Date().timeIntervalSince(startTime)
        let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0

        lock.withLock {
            totalRequests += 1
            totalTokensGenerated += UInt64(completionTokens)
            totalInferenceTime += elapsed
        }

        metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)
        RequestLogStore.shared.finish(
            request: request, model: request.model,
            kind: isVLM ? .vlm : .llm,
            tps: tps, promptTokens: promptTokenCount,
            completionTokens: completionTokens, durationMs: elapsed * 1000,
            finishReason: finishReason.rawValue)

        let speculation = speculationMeter.totals
        if speculation.proposed > 0 {
            let acceptRate = Double(speculation.accepted) / Double(speculation.proposed)
            NovaMLXLog.info(
                "[Engine] Generated \(completionTokens) tokens (\(String(format: "%.1f", tps)) tok/s) [\(request.model)] speculation verified=\(speculation.proposed) accepted=\(speculation.accepted) accept=\(String(format: "%.0f%%", acceptRate * 100))"
            )
        } else {
            NovaMLXLog.info("[Engine] Generated \(completionTokens) tokens (\(String(format: "%.1f", tps)) tok/s) [\(request.model)]")
        }

        let trimmedText = Self.scrubControlTokens(Self.trimControlTokens(generatedText, patterns: Self.controlTokensForModel(modelId: request.model)))
        let calibrationTemperatures = adaptiveVerifyKey.map {
            AdaptiveVerifyCalibrator.shared.temperatures(for: $0)
        }

        return InferenceResult(
            id: request.id, model: request.model, text: trimmedText,
            toolCalls: collectedToolCalls.isEmpty ? nil : collectedToolCalls,
            tokensPerSecond: tps, promptTokens: promptTokenCount, completionTokens: completionTokens,
            finishReason: finishReason,
            draftTokensProposed: speculation.proposed,
            draftTokensAccepted: speculation.accepted,
            decodeTokensPerSecond: decodeTokensPerSecond,
            adaptiveVerifyTemperatures: calibrationTemperatures
        )
    }

    /// A stateful session client (OpenCode and friends) sends the full
    /// conversation on every request — the server-side session adds nothing
    /// while forcing Flint onto the slow serial session path, where a real
    /// OpenCode conversation (20K+ cached tokens, tool exchanges) showed
    /// 150–260s times-to-first-token. Flint's normal path already reuses the
    /// prompt prefix (`select_prefix`), so such requests bypass the session.
    /// Stateless clients (one new user message per request) keep it.
    public static func sessionClientHoldsHistory(_ request: InferenceRequest, family: ModelFamily) -> Bool {
        guard family == .flint else { return false }
        return request.messages.contains { $0.role == .assistant || $0.role == .tool }
    }

    public func stream(_ request: InferenceRequest) -> AsyncThrowingStream<Token, Error> {
        // Dispatch to specialized paths based on request fields
        if let sessionId = request.sessionId,
           !Self.sessionClientHoldsHistory(
               request, family: getContainer(for: request.model)?.identifier.family ?? .qwen) {
            return streamWithSession(request, sessionId: sessionId)
        }
        if request.jsonSchemaDef != nil || request.responseFormat == .jsonObject ||
            request.regexPattern != nil || request.gbnfGrammar != nil {
            return streamWithProcessor(request)
        }

        return AsyncThrowingStream { continuation in
            let task = Task(executorPreference: MLXGPUExecutor.shared) {
                await MLXGPUExecutor.shared.resumeOnPinnedThread()
                do {
                    guard let container = self.getContainer(for: request.model) else {
                        throw NovaMLXError.modelNotFound(request.model)
                    }
                    guard let mlxContainer = container.mlxContainer else {
                        throw NovaMLXError.inferenceFailed("Model not loaded")
                    }

                    self.lock.withLock { self.activeCount += 1 }

                    let hasImages = request.messages.contains { msg in
                        guard let imgs = msg.images, !imgs.isEmpty else { return false }
                        return true
                    }

                    let userInput = try await self.buildUserInput(request: request, hasImages: hasImages)

                    var input = try await mlxContainer.prepare(input: userInput)

                    let promptTokenCount = input.text.tokens.size
                    let maxTokens = try self.outputTokenBudget(
                        request: request, config: container.config, promptTokens: Int(promptTokenCount))
                    let parameters = self.buildGenerateParameters(
                        request: request, config: container.config,
                        settings: self.settingsProvider?(request.model),
                        outputBudget: maxTokens)

                    // Context window check with accurate token count (after chat template)
                    let streamSettings = self.settingsProvider?(request.model)
                    let streamContextLength = streamSettings?.maxContextWindow ?? container.config.contextLength
                    if Int(promptTokenCount) + maxTokens > streamContextLength {
                        throw NovaMLXError.contextWindowExceeded(
                            promptTokens: Int(promptTokenCount), maxTokens: maxTokens, contextLength: streamContextLength
                        )
                    }

                    try await self.preflightCheck(modelId: request.model, promptTokens: Int(promptTokenCount), maxTokens: maxTokens)

                    // Fetch model early so we can probe cache type for RotatingKVCache.
                    let baseProcessor = parameters.processor()
                    let model = await mlxContainer.perform { context in SendableBox(context.model) }
                    let mlxTokenizer = await mlxContainer.tokenizer
                    let modelConfig = await mlxContainer.configuration

                    // Probe model cache type. If any layer is RotatingKVCache (sliding window),
                    // prefix cache is incompatible — skip fetch to avoid wasted SSD I/O.
                    // usesRotatingKV sees through decode wrappers so a proxy cannot turn this off.
                    let isVLM = container.config.modelType == .vlm
                    let probeCache = try model.value.newCache(parameters: parameters)
                    let modelUsesRotating = CacheBlockExtractor.usesRotatingKV(probeCache)

                    // Capture prompt tokens for prefix cache storage + loading.
                    // Skip VLM, RotatingKVCache, and GatedDeltaNet (hybrid conv
                    // state is not safe to serialize after a long prefill).
                    let streamRotatingCapacity = CacheBlockExtractor.smallestRotatingCapacity(probeCache)
                    let streamRotatingSafe =
                        !modelUsesRotating
                        || (streamRotatingCapacity != Int.max
                            && streamRotatingCapacity >= promptTokenCount + (request.maxTokens ?? 0) + 64)
                    let allPromptTokens: [Int]?
                    let prefixResult: PrefixCacheManager.PrefixResult?
                    let streamHybridPrefixEnabled =
                        ProcessInfo.processInfo.environment["NOVA_HYBRID_PREFIX_CACHE"] != "0"
                    if !isVLM, streamRotatingSafe,
                        (!container.config.hasLinearAttention || streamHybridPrefixEnabled),
                       let _ = self.getOrCreatePrefixCacheManager(
                           modelId: request.model, ramOnly: container.config.hasLinearAttention),
                       promptTokenCount > 0 {
                        let tokens = input.text.tokens.asArray(Int32.self).map { Int($0) }
                        allPromptTokens = tokens
                        prefixResult = self.getOrCreatePrefixCacheManager(
                            modelId: request.model, ramOnly: container.config.hasLinearAttention
                        )?.fetchPrefix(
                            tokenIds: tokens,
                            requireAnchor: container.config.hasLinearAttention)
                    } else {
                        allPromptTokens = nil
                        prefixResult = nil
                    }

                    let processor = self.composeWithTurnStop(
                        baseProcessor: baseProcessor,
                        modelId: request.model,
                        container: container,
                        tokenizer: container.tokenizer ?? Tokenizer(encode: { _ in [] }, decode: { _ in "" }, eosToken: nil, eosTokenId: nil),
                        modelConfig: modelConfig,
                        request: request,
                        parameters: parameters
                    )

                    let sampler = parameters.sampler()

                    // Image/video VLM streaming: run entire generation inside perform.
                    // TokenIterator runs model forward passes outside perform, producing
                    // bad logits when vision features must merge. Text-only Qwen4-Exp
                    // (Flash-Next) is a language forward and must stream token-by-token
                    // or a 128-token think dump is scrubbed down to 2 visible tokens
                    // and reported as finish=length.
                    if isVLM && hasImages {
                        let tokenIds = input.text.tokens.asArray(Int32.self).map { Int($0) }
                        let reqTag = request.id.uuidString.prefix(8).description

                        let stopTokenIds: Set<Int> = {
                            // §2.9: defensive family-canonical injection (mirror of non-stream VLM path).
                            var ids = MLXEngine.defensiveEosTokenIds(for: modelConfig, container: container)
                            if let eosId = container.tokenizer?.eosTokenId { ids.insert(eosId) }
                            return ids
                        }()

                        let startTime = Date()
                        var kvCache = try model.value.newCache(parameters: parameters)
                        let cacheBox = MutableSendableBox<[KVCache]?>(kvCache)
                        let samplerBox = SamplerBox(sampler)
                        let unknownTokenId = mlxTokenizer.unknownTokenId
                        // VLM streaming runs the entire generation inside
                        // `mlxContainer.perform`, so we manually thread the
                        // LogitProcessor chain (repetition penalty +
                        // TurnStopProcessor multi-token hallucination detection).
                        // Without this, the chain built above by
                        // `engine.composeWithTurnStop` is silently dropped on
                        // VLM requests. Mirrors the non-stream VLM fix.
                        let processorBox = ProcessorBox(processor)

                        // Box the LMInput image/video payload for @Sendable closure capture
                        // (mirrors the non-stream VLM fix). model.prepare() reads the merged image
                        // pixels from LMInput.image, so we must pass the full LMInput — not raw
                        // token IDs — to the prefill call. The `do` releases those pages
                        // before clearCache.
                        let streamGeneratedIds: [Int]
                        let streamPrefillSec: Double
                        let streamDecodeSec: Double
                        var completionTokens = 0
                        var finishReason: FinishReason = .stop
                        do {
                        let prefillImage = input.image
                        let prefillVideo = input.video
                        let prefillTextTokens = input.text.tokens
                        let imageBox = SendableBox<LMInput.ProcessedImage?>(prefillImage)
                        let videoBox = SendableBox<LMInput.ProcessedVideo?>(prefillVideo)
                        let promptTokensBox = SendableBox<MLXArray>(prefillTextTokens)
                        let layoutOCR = model.value is UnlimitedOCR
                        let detokenizer = VLMStreamDetokenizer { ids in
                            mlxTokenizer.decode(tokenIds: ids)
                        }

                        let genResult = try await mlxContainer.perform { context in
                            let modelObj = context.model
                            let caches = cacheBox.value!
                            let begun = Date()

                            // Prefill — VLM MUST use model.prepare() so image features are merged.
                            let inputTokens = MLXArray(tokenIds.map { Int32($0) }).reshaped(1, tokenIds.count)
                            let vlmInput = LMInput(
                                text: .init(tokens: promptTokensBox.value),
                                image: imageBox.value,
                                video: videoBox.value)
                            let prepareResult = try modelObj.prepare(
                                vlmInput, cache: caches, state: nil, prefill: .init())
                            let logits: MLXArray
                            switch prepareResult {
                            case .logits(let output):
                                logits = output.logits
                            case .tokens(let remainingText):
                                logits = modelObj(remainingText.tokens.reshaped(1, remainingText.tokens.size), cache: caches)
                            }

                            processorBox.value?.prompt(inputTokens)

                            // One host sync per sampled id. `eval` of the full
                            // vocabulary plus a second eval of the token was
                            // three round-trips per step.
                            var currentToken: MLXArray = logits
                            var generatedIds: [Int] = []
                            func sample(_ raw: MLXArray, generated: [Int]) -> Int {
                                var ready = processorBox.value?.process(logits: raw) ?? raw
                                if layoutOCR {
                                    ready = Self.banRepeatedNGrams(
                                        ready, generated: generated, eos: stopTokenIds)
                                }
                                let sampled = samplerBox.value.sample(logits: ready)
                                let tokenId = sampled.item(Int.self)
                                processorBox.value?.didSample(token: sampled)
                                currentToken = sampled
                                return tokenId
                            }
                            func emit(_ tokenId: Int) {
                                generatedIds.append(tokenId)
                                let text = detokenizer.push(tokenId)
                                continuation.yield(Token(id: tokenId, text: text))
                            }

                            let tid = sample(logits[0..., -1, 0...], generated: generatedIds)
                            eval(caches)
                            MLXMemoryGate.clearCache()
                            let prefillSec = Date().timeIntervalSince(begun)
                            let decodeBegan = Date()
                            let unknownStops = !layoutOCR && tid == unknownTokenId
                            if unknownStops || stopTokenIds.contains(tid) {
                                NovaMLXLog.warning("[VLM-Stream] first token \(tid) is stop token — returning empty (promptTokens=\(tokenIds.count))")
                                return SendableBox((generatedIds, prefillSec, 0.0))
                            }
                            emit(tid)

                            var count = 1
                            while count < maxTokens {
                                if Task.isCancelled { break }
                                let stepLogits = modelObj(currentToken.reshaped(1, 1), cache: caches)
                                let tokenId = sample(stepLogits[0..., -1, 0...], generated: generatedIds)
                                let stepUnknown = !layoutOCR && tokenId == unknownTokenId
                                if stepUnknown || stopTokenIds.contains(tokenId) {
                                    if count < 3 {
                                        NovaMLXLog.warning("[VLM-Stream] early stop at token=\(tokenId) after \(count) steps (promptTokens=\(tokenIds.count))")
                                    }
                                    break
                                }
                                emit(tokenId)
                                count += 1
                            }

                            let decodeSec = Date().timeIntervalSince(decodeBegan)
                            return SendableBox((generatedIds, prefillSec, decodeSec))
                        }

                            let unpacked = genResult.value
                            streamGeneratedIds = unpacked.0
                            streamPrefillSec = unpacked.1
                            streamDecodeSec = unpacked.2
                        }
                        kvCache = []
                        cacheBox.value = nil
                        input = LMInput(tokens: MLXArray([Int32(0)]))
                        MLXMemoryGate.clearCache()
                        completionTokens = streamGeneratedIds.count

                        if completionTokens >= maxTokens { finishReason = .length }

                        let elapsed = Date().timeIntervalSince(startTime)
                        let decodeTps = streamDecodeSec > 0 ? Double(max(completionTokens - 1, 0)) / streamDecodeSec : 0

                        NovaMLXLog.info("[STREAM:\(reqTag)] VLM: tokens=\(completionTokens), stopReason=\(finishReason), prefill=\(String(format: "%.2f", streamPrefillSec))s decode=\(String(format: "%.1f", decodeTps)) tok/s")

                        self.lock.withLock {
                            self.totalRequests += 1
                            self.totalTokensGenerated += UInt64(completionTokens)
                            self.totalInferenceTime += elapsed
                        }
                        self.metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)

                        RequestLogStore.shared.finish(
                            request: request, model: request.model,
                            kind: .vlm,
                            tps: decodeTps, promptTokens: Int(promptTokenCount),
                            completionTokens: completionTokens, durationMs: elapsed * 1000,
                            finishReason: finishReason.rawValue)

                        continuation.yield(Token(id: 0, text: "", finishReason: finishReason, promptTokens: Int(promptTokenCount)))
                        continuation.finish()
                        self.lock.withLock { self.activeCount -= 1 }
                        self.deferredClearCache()
                        return
                    }

                    // Build effective input and cache — use prefix cache hit if valid
                    var effectiveInput = input
                    let kvCache: [KVCache]
                    if let result = prefixResult, result.cachedTokenCount > 0, let restored = result.cache {
                        let freshCaches = try model.value.newCache(parameters: parameters)
                        var cacheValid = restored.count == freshCaches.count
                        if cacheValid {
                            for i in 0..<restored.count {
                                let rType = String(describing: type(of: restored[i]))
                                let fType = String(describing: type(of: freshCaches[i]))
                                guard rType == fType else { cacheValid = false; break }
                                let isKV = restored[i] is KVCacheSimple
                                    || restored[i] is RotatingKVCache
                                    || restored[i] is ChunkedKVCache
                                    || restored[i] is QuantizedKVCache
                                if isKV {
                                    let state = restored[i].state
                                    guard state.count == 2, state.allSatisfy({ $0.ndim == 4 }) else {
                                        cacheValid = false; break
                                    }
                                }
                                // Fixed-size caches: type match is sufficient
                                if !cacheValid { break }
                            }
                        }
                        if cacheValid {
                            let cachedTokenCount = result.cachedTokenCount
                            let streamRestoredCapacity = CacheBlockExtractor.smallestRotatingCapacity(restored)
                            let streamRestoredSafe = streamRestoredCapacity == Int.max
                                || streamRestoredCapacity >= cachedTokenCount + result.remainingTokenIds.count
                                    + (request.maxTokens ?? 0) + 64
                            if !streamRestoredSafe {
                                NovaMLXLog.info("[STREAM:\(request.id.uuidString.prefix(8))] Prefix cache: rotating ring too small for prompt budget — skipping")
                                kvCache = try model.value.newCache(parameters: parameters)
                            } else {
                                for layer in restored {
                                    if let kv = layer as? BaseKVCache { kv.offset = cachedTokenCount }
                                }
                                NovaMLXLog.info("[STREAM:\(request.id.uuidString.prefix(8))] Prefix cache HIT: \(cachedTokenCount) cached, \(result.remainingTokenIds.count) remaining")
                                let remainingTokens = MLXArray(result.remainingTokenIds.map { Int32($0) })
                                effectiveInput = LMInput(text: .init(tokens: remainingTokens))
                                kvCache = restored
                            }
                        } else {
                            NovaMLXLog.warning("[STREAM:\(request.id.uuidString.prefix(8))] Prefix cache: validation failed — using fresh cache")
                            kvCache = try model.value.newCache(parameters: parameters)
                        }
                    } else {
                        kvCache = try model.value.newCache(parameters: parameters)
                    }
                    let kvCacheBox = MutableSendableBox<[KVCache]?>(kvCache)
                    var streamAdaptiveVerifyKey: String?
                    defer { finishAdaptiveVerifyRequest(key: streamAdaptiveVerifyKey) }

                    // Try creating iterator with restored cache; fall back to fresh on error
                    let iterator: any TokenIteratorProtocol
                    if let draftModelId = request.draftModel,
                       DSparkDrafterStore.isLoadableDSparkDraft(modelId: draftModelId)
                    {
                        // DSpark drafters ship no tokenizer, so they never enter the model
                        // pool — DSparkDrafterStore lazy-loads them and DSparkTokenIterator
                        // drives them.
                        let tag = String(request.id.uuidString.prefix(8))
                        do {
                            if Int(promptTokenCount) <= ResourceLimits.dflashMaxPromptTokens,
                               let target = model.value as? any DFlashTarget
                            {
                                let drafter = try DSparkDrafterStore.shared.drafter(
                                    for: NovaMLXPaths.directory(forModelId: draftModelId))
                                let verifyConfig = adaptiveVerifyConfig(for: request)
                                let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                                    target: request.model, draft: draftModelId)
                                beginAdaptiveVerifyRequest(key: calibrationKey)
                                streamAdaptiveVerifyKey = calibrationKey
                                var dsparkIterator = try DSparkTokenIterator(
                                    input: effectiveInput,
                                    target: target,
                                    drafter: drafter,
                                    mainCache: kvCache,
                                    parameters: parameters,
                                    processor: processor,
                                    verifyConfig: verifyConfig,
                                    calibrationKey: calibrationKey
                                )
                                dsparkIterator.onSpeculationRound = { round in
                                    guard round.cap > 0 else { return }
                                    NovaMLXLog.info("[STREAM:\(tag)] DSpark \(round.trace)")
                                }
                                iterator = dsparkIterator
                                NovaMLXLog.info(
                                    "[STREAM:\(tag)] DSpark draft=\(draftModelId) block=\(drafter.config.blockSize) kdraft=\(drafter.kdraft) verify=\(verifyConfig.summary) \(AdaptiveVerifyCalibrator.shared.summary(for: calibrationKey))"
                                )
                            } else {
                                NovaMLXLog.info(
                                    "[STREAM:\(tag)] Skipping DSpark — prompt \(promptTokenCount) > \(ResourceLimits.dflashMaxPromptTokens) tok or target lacks hidden-state taps"
                                )
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        } catch {
                            NovaMLXLog.warning("[STREAM:\(tag)] DSparkTokenIterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                            do {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } catch {
                                NovaMLXLog.error("[STREAM:\(tag)] TokenIterator failed: \(error.localizedDescription) — falling back to full prefill")
                                let freshCache = try model.value.newCache(parameters: parameters)
                                kvCacheBox.value = freshCache
                                iterator = try TokenIterator(
                                    input: input, model: model.value,
                                    cache: freshCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        }
                    } else if let draftModelId = request.draftModel,
                              NovaMLXEngine.isDFlashDraftConfig(at: NovaMLXPaths.directory(forModelId: draftModelId))
                    {
                        let tag = String(request.id.uuidString.prefix(8))
                        do {
                            let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                                target: request.model, draft: draftModelId)
                            beginAdaptiveVerifyRequest(key: calibrationKey)
                            streamAdaptiveVerifyKey = calibrationKey
                            if var dflashIterator = try openDFlashIterator(
                                model: model.value,
                                draftModelId: draftModelId,
                                input: effectiveInput,
                                cache: kvCache,
                                parameters: parameters,
                                processor: processor,
                                promptTokenCount: Int(promptTokenCount),
                                logTag: "STREAM:\(tag)",
                                verifyConfig: adaptiveVerifyConfig(for: request),
                                calibrationKey: calibrationKey
                            ) {
                                dflashIterator.onSpeculationRound = { round in
                                    let profile = ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PROFILE"] == "1"
                                    guard round.cap > 0 || profile else { return }
                                    NovaMLXLog.info("[DFlash:\(tag)] \(round.trace)")
                                }
                                iterator = dflashIterator
                            } else {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        } catch {
                            NovaMLXLog.warning("[STREAM:\(tag)] DFlashTokenIterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                            do {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } catch {
                                NovaMLXLog.error("[STREAM:\(tag)] TokenIterator failed: \(error.localizedDescription) — falling back to full prefill")
                                let freshCache = try model.value.newCache(parameters: parameters)
                                kvCacheBox.value = freshCache
                                iterator = try TokenIterator(
                                    input: input, model: model.value,
                                    cache: freshCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        }
                    } else if let draftModelId = request.draftModel,
                              NovaMLXEngine.isMtpDraftConfig(at: NovaMLXPaths.directory(forModelId: draftModelId))
                    {
                        let tag = String(request.id.uuidString.prefix(8))
                        do {
                            if let mtpIterator = try await openQwenMtpIterator(
                                model: model.value,
                                draftModelId: draftModelId,
                                input: effectiveInput,
                                cache: kvCache,
                                parameters: parameters,
                                processor: processor,
                                numDraftTokens: request.numDraftTokens,
                                logTag: "STREAM:\(tag)"
                            ) {
                                iterator = mtpIterator
                            } else {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        } catch {
                            NovaMLXLog.warning("[STREAM:\(tag)] Qwen MTP verify failed: \(error.localizedDescription) — serial decode")
                            do {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } catch {
                                NovaMLXLog.error("[STREAM:\(tag)] TokenIterator failed: \(error.localizedDescription) — falling back to full prefill")
                                let freshCache = try model.value.newCache(parameters: parameters)
                                kvCacheBox.value = freshCache
                                iterator = try TokenIterator(
                                    input: input, model: model.value,
                                    cache: freshCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        }
                    } else if let draftModelId = request.draftModel,
                       let draftContainer = self.getContainer(for: draftModelId),
                       let draftMlxContainer = draftContainer.mlxContainer {
                        // Speculative decoding with a draft model
                        let draftModel = await draftMlxContainer.perform { context in SendableBox(context.model) }
                        var draftParams = parameters
                        draftParams.kvBits = nil
                        let draftCache = try draftModel.value.newCache(parameters: draftParams)
                        let numDraft = request.numDraftTokens ?? 4

                        do {
                            let tag = String(request.id.uuidString.prefix(8))
                            let dflashDrafter = dflashDrafterReady(draftModel.value, draftModelId: draftModelId)
                            let dflashCanTap = model.value is any DFlashTarget
                                || DFlashHooks.make(model: model.value) != nil
                            if parameters.temperature <= 0,
                               Int(promptTokenCount) <= ResourceLimits.dflashMaxPromptTokens,
                               let drafter = dflashDrafter, drafter.hasSpeculativeWeights, dflashCanTap
                            {
                                let verifyConfig = adaptiveVerifyConfig(for: request)
                                let calibrationKey = AdaptiveVerifyCalibrator.pairKey(
                                    target: request.model, draft: draftModelId)
                                beginAdaptiveVerifyRequest(key: calibrationKey)
                                streamAdaptiveVerifyKey = calibrationKey
                                var dflashIterator = try DFlashTokenIterator(
                                    input: effectiveInput,
                                    model: model.value,
                                    drafter: drafter,
                                    mainCache: kvCache,
                                    parameters: parameters,
                                    processor: processor,
                                    verifyConfig: verifyConfig,
                                    calibrationKey: calibrationKey
                                )
                                dflashIterator.onSpeculationRound = { round in
                                    let profile = ProcessInfo.processInfo.environment["NOVAMLX_DFLASH_PROFILE"] == "1"
                                    guard round.cap > 0 || profile else { return }
                                    NovaMLXLog.info("[STREAM:\(tag)] DFlash \(round.trace)")
                                }
                                iterator = dflashIterator
                                NovaMLXLog.info(
                                    "[STREAM:\(tag)] DFlash2 path selector draft=\(draftModelId) block=\(drafter.config.blockSize) verify=\(verifyConfig.summary) \(AdaptiveVerifyCalibrator.shared.summary(for: calibrationKey))"
                                )
                            } else if dflashDrafter != nil {
                                if parameters.temperature > 0 {
                                    NovaMLXLog.info(
                                        "[STREAM:\(tag)] DFlash2 '\(draftModelId)' idle — temperature \(parameters.temperature) > 0; one-token decode"
                                    )
                                } else if dflashDrafter?.hasSpeculativeWeights != true {
                                    NovaMLXLog.info(
                                        "[STREAM:\(tag)] DFlash2 '\(draftModelId)' has no path-selector weights — plain decode"
                                    )
                                } else if !dflashCanTap {
                                    NovaMLXLog.info(
                                        "[STREAM:\(tag)] DFlash2 '\(draftModelId)' target has no hidden-state taps — plain decode"
                                    )
                                } else {
                                    NovaMLXLog.info(
                                        "[STREAM:\(tag)] Skipping DFlash2 — prompt \(promptTokenCount) > \(ResourceLimits.dflashMaxPromptTokens) tok"
                                    )
                                }
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } else if MtpVerifyRouting.route(
                                draftIsQwenMtpConfig: false,
                                temperature: parameters.temperature,
                                nativeHeadMatched: Self.isMtpTargetModel(model.value) && Self.mtpHeadBlock(draftModel.value) >= 2
                            ) == .nativeStubDisabled {
                                logNativeMtpStubDisabled(tag: "STREAM:\(String(request.id.uuidString.prefix(8)))")
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } else {
                                let specIterator = try SpeculativeTokenIterator(
                                    input: effectiveInput,
                                    mainModel: model.value,
                                    draftModel: draftModel.value,
                                    mainCache: kvCache,
                                    draftCache: draftCache,
                                    parameters: parameters,
                                    numDraftTokens: numDraft
                                )
                                NovaMLXLog.info("[STREAM:\(request.id.uuidString.prefix(8))] Speculative decoding: draft=\(draftModelId), numDraft=\(numDraft)")
                                iterator = specIterator
                            }
                        } catch {
                            NovaMLXLog.warning("[STREAM:\(request.id.uuidString.prefix(8))] Speculative/MTP iterator failed: \(error.localizedDescription) — falling back to normal TokenIterator")
                            do {
                                iterator = try TokenIterator(
                                    input: effectiveInput, model: model.value,
                                    cache: kvCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            } catch {
                                NovaMLXLog.error("[STREAM:\(request.id.uuidString.prefix(8))] TokenIterator failed: \(error.localizedDescription) — falling back to full prefill")
                                let freshCache = try model.value.newCache(parameters: parameters)
                                kvCacheBox.value = freshCache
                                iterator = try TokenIterator(
                                    input: input, model: model.value,
                                    cache: freshCache,
                                    processor: processor, sampler: sampler,
                                    maxTokens: maxTokens
                                )
                            }
                        }
                    } else {
                        do {
                            if MtpVerifyRouting.route(
                                draftIsQwenMtpConfig: false,
                                temperature: parameters.temperature,
                                nativeHeadMatched: request.useNativeMtp != false
                                    && !Qwen4MtpRouting.isQwen4(model.value) && Self.isMtpTargetModel(model.value) && !(model.value is BailingMoeV3Model)
                                    && Self.mtpHeadBlock(model.value) >= 2
                            ) == .nativeStubDisabled {
                                logNativeMtpStubDisabled(tag: "STREAM:\(String(request.id.uuidString.prefix(8)))")
                            }
                            let glmInput = await self.glmReboundInput(
                                effectiveInput, family: container.identifier.family, mlxContainer: mlxContainer)
                            iterator = try Self.openDecodeIterator(
                                input: glmInput, model: model.value,
                                cache: kvCache,
                                processor: processor, sampler: sampler,
                                parameters: parameters, maxTokens: maxTokens,
                                request: request,
                                stopIds: Self.chatStopIds(modelConfig: modelConfig, container: container))
                        } catch {
                            NovaMLXLog.error("[STREAM:\(request.id.uuidString.prefix(8))] Prefix cache iterator failed: \(error.localizedDescription) — falling back to full prefill")
                            let freshCache = try model.value.newCache(parameters: parameters)
                            kvCacheBox.value = freshCache
                            iterator = try Self.openDecodeIterator(
                                input: input, model: model.value,
                                cache: freshCache,
                                processor: processor, sampler: sampler,
                                parameters: parameters, maxTokens: maxTokens,
                                request: request,
                                stopIds: Self.chatStopIds(modelConfig: modelConfig, container: container))
                        }
                    }

                    // Hybrid prefix anchor: capture the recurrent states at
                    // exactly the prefill boundary. Every iterator above
                    // prefills during construction, and decode steps replace
                    // (never mutate) the state arrays, so these COW references
                    // stay at promptLen while generation continues below.
                    var hybridAnchorStates: [[MLXArray]] = []
                    if container.config.hasLinearAttention, streamHybridPrefixEnabled {
                        hybridAnchorStates = CacheBlockExtractor.snapshotFixedStates(kvCache)
                    }

                    let ticketBytesPerToken = container.kvMemoryOverride ?? container.config.kvMemoryBytesPerToken ?? 262144
                    let ticket = self.createGenerationTicket(promptTokens: Int(promptTokenCount), maxTokens: maxTokens, bytesPerToken: ticketBytesPerToken)
                    let (stream, _) = generateTask(
                        promptTokenCount: promptTokenCount,
                        modelConfiguration: modelConfig,
                        tokenizer: mlxTokenizer,
                        iterator: iterator,
                        wiredMemoryTicket: ticket
                    )

                    var finishReason: FinishReason = .stop
                    var completionTokens = 0
                    var infoStopReason: String = "none"
                    var streamAccumulated = ""
                    var streamYieldedCount = 0
                    let controlPatterns = Self.controlTokensForModel(modelId: request.model)
                    let startTime = Date()
                    let reqTag = request.id.uuidString.prefix(8).description

                    let isHarmonyModel = container.identifier.family == .gptOss
                    var currentHarmonyChannel: String? = nil

                    for await generation in stream {
                        if Task.isCancelled {
                            NovaMLXLog.error("[STREAM:\(reqTag)] Task cancelled during generation after \(completionTokens) tokens")
                            break
                        }
                        switch generation {
                        case .chunk(let text):
                            let (rawText, shouldStop) = Self.filterControlInChunk(text, accumulated: &streamAccumulated, yieldedCount: &streamYieldedCount, patterns: controlPatterns)
                            let cleanText = Self.scrubControlTokens(rawText)
                            if text.contains("<|turn") {
                                NovaMLXLog.warning("[STREAM:\(reqTag)] <|turn> in chunk: raw=\(rawText.count) clean=\(cleanText.count) stop=\(shouldStop) patterns=\(controlPatterns.prefix(3))")
                            }
                            if !cleanText.isEmpty {
                                completionTokens += 1
                                var channels: [HarmonyChannel]? = nil
                                if isHarmonyModel {
                                    if let detectedChannel = Self.detectHarmonyChannel(in: streamAccumulated) {
                                        if detectedChannel != currentHarmonyChannel {
                                            currentHarmonyChannel = detectedChannel
                                        }
                                    }
                                    if let ch = currentHarmonyChannel {
                                        channels = [HarmonyChannel(channel: ch, text: cleanText)]
                                    }
                                }
                                continuation.yield(Token(id: 0, text: cleanText, channels: channels))
                            }
                            if shouldStop { break }
                        case .info(let info):
                            completionTokens = info.generationTokenCount
                            infoStopReason = String(describing: info.stopReason)
                            if case .length = info.stopReason { finishReason = .length }
                            logGlmChatDecode(
                                container: container,
                                model: model.value,
                                promptTokens: Int(promptTokenCount),
                                generationTokens: info.generationTokenCount,
                                tokensPerSecond: info.tokensPerSecond)
                            logQwenMtpCompletion(info, tag: reqTag)
                            NovaMLXLog.debug("[STREAM:\(reqTag)] Info: tokens=\(info.generationTokenCount), stopReason=\(infoStopReason), tps=\(String(format: "%.1f", info.tokensPerSecond))")
                        case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                continuation.yield(Token(id: 0, text: "", toolCall: tcResult))
                        case .rejectedToolCall:
                            break
                        }
                    }

                    NovaMLXLog.debug("[STREAM:\(reqTag)] Loop ended: completionTokens=\(completionTokens), taskCancelled=\(Task.isCancelled), infoStopReason=\(infoStopReason)")

                    // Store KV cache in prefix cache for future requests
                    if let tokenArray = allPromptTokens,
                       let prefixCache = self.getOrCreatePrefixCacheManager(
                           modelId: request.model, ramOnly: container.config.hasLinearAttention),
                       let kvCache = kvCacheBox.value {
                        if container.config.hasLinearAttention {
                            prefixCache.storeAnchoredCache(
                                tokenIds: tokenArray, cache: kvCache,
                                fixedStateAnchor: hybridAnchorStates)
                        } else {
                            prefixCache.storeCache(tokenIds: tokenArray, cache: kvCache)
                        }
                    }

                    let elapsed = Date().timeIntervalSince(startTime)
                    self.lock.withLock {
                        self.totalRequests += 1
                        self.totalTokensGenerated += UInt64(completionTokens)
                        self.totalInferenceTime += elapsed
                    }

                    self.metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)

                    let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0
                    RequestLogStore.shared.finish(
                        request: request, model: request.model,
                        kind: isVLM ? .vlm : .llm,
                        tps: tps, promptTokens: Int(promptTokenCount),
                        completionTokens: completionTokens, durationMs: elapsed * 1000,
                        finishReason: finishReason.rawValue)

                    finishAdaptiveVerifyRequest(key: streamAdaptiveVerifyKey)
                    continuation.yield(Token(id: 0, text: "", finishReason: finishReason, promptTokens: Int(promptTokenCount)))
                    continuation.finish()
                } catch {
                    // Variables from `do` scope (promptTokenCount, isVLM, startTime)
                    // aren't accessible here — finalize with best-effort defaults.
                    RequestLogStore.shared.finish(
                        model: request.model,
                        kind: .llm,
                        status: .error,
                        tps: 0, promptTokens: 0,
                        completionTokens: 0, durationMs: 0,
                        error: error.localizedDescription,
                        requestId: request.httpRequestId)
                    continuation.finish(throwing: error)
                }

                self.lock.withLock { self.activeCount -= 1 }
                self.deferredClearCache()
            }

            self.lock.withLock { self.activeTasks[request.id] = task }

            continuation.onTermination = { _ in
                task.cancel()
                _ = self.lock.withLock { self.activeTasks.removeValue(forKey: request.id) }
            }
        }
    }

    public func abort(requestId: UUID) {
        lock.withLock {
            activeTasks[requestId]?.cancel()
            activeTasks.removeValue(forKey: requestId)
        }
        NovaMLXLog.info("[Engine] Aborting request: \(requestId)")
    }

    public var currentActiveCount: Int { lock.withLock { activeCount } }
    public var loadedModelCount: Int { pool.loadedModelCount }
    public func listLoadedModels() -> [String] { pool.loadedModelIds }

    /// Chat/backbone models only — MTP/DFlash companions do not count toward auto-exclusive.
    public var chatLoadedCount: Int {
        pool.loadedModelIds.filter { id in
            let dir = NovaMLXPaths.directory(forModelId:id)
            return !NovaMLXEngine.isMtpDraftConfig(at: dir)
                && !NovaMLXEngine.isDFlashDraftConfig(at: dir)
                && !NovaMLXEngine.isDSparkDraftConfig(at: dir)
                && !ResourceLimits.isCompanionDraftModelId(id)
        }.count
    }

    public static func recommendedGpuBytes() -> UInt64 {
        GPU.maxRecommendedWorkingSetBytes().map { UInt64($0) } ?? 0
    }

    /// Apply GPU/RAM sliders. One loaded chat model fills the envelope (auto-exclusive).
    public func applyResourceLimits(
        gpuRaw: String? = nil,
        ramRaw: String? = nil
    ) async {
        let cfg = await NovaMLXConfiguration.shared.serverConfig
        let gpuSpec = gpuRaw ?? cfg.maxGpuMemory
        let ramSpec = ramRaw ?? cfg.maxProcessMemory
        let phys = ProcessInfo.processInfo.physicalMemory
        let rec = Self.recommendedGpuBytes()
        let ramBytes = ResourceLimits.resolvedBytes(raw: ramSpec, physicalRAM: phys)
        let gpuUnclamped = ResourceLimits.resolvedBytes(
            raw: gpuSpec, physicalRAM: phys,
            recommendedGpuBytes: rec > 0 ? rec : nil
        )
        let gpuBytes = ResourceLimits.clampedGpuBytes(gpu: gpuUnclamped, ram: ramBytes)
        let exclusive = ResourceLimits.isAutoExclusive(chatModelCount: chatLoadedCount)

        MLX.Memory.memoryLimit = Int(gpuBytes)
        MLX.Memory.cacheLimit = ResourceLimits.cacheLimitBytes(
            gpuLimit: gpuBytes, autoExclusive: exclusive
        )
        await budgetTracker.setGpuLimit(gpuBytes)
        await budgetTracker.setHeadroomPercent(ResourceLimits.kvHeadroomPercent(autoExclusive: exclusive))
        await memoryEnforcer?.updateLimit(ProcessMemoryLimit.parse(ramSpec))

        NovaMLXLog.info(
            "[Engine] resourceLimits gpu=\(gpuBytes / 1_048_576)MB ram=\(ramBytes / 1_048_576)MB autoExclusive=\(exclusive) cache=\(MLX.Memory.cacheLimit) chatModels=\(chatLoadedCount)"
        )
    }

    public var gpuActiveMemory: UInt64 { MLXMemoryGate.activeBytes() }

    /// Drops page images and KV caches stashed by the last VLM generate.
    /// Call after the worker has written the result line. Doing it earlier
    /// races the tokenizer and the stdout write never happens.
    public func reapVLMWorkingSets() {
        VLMDeferredRelease.drain()
    }

    /// Wire settings provider into the memory enforcer and start 1s polling.
    /// Call once after config is loaded. The abortAllHandler cancels active
    /// inference tasks so KV cache is freed in single-model scenarios.
    public func startMemoryEnforcer() async {
        guard let enforcer = memoryEnforcer else { return }
        await enforcer.setAbortAllHandler { [weak self] in
            guard let self else { return }
            let tasks = self.lock.withLock { self.activeTasks.values }
            for task in tasks { task.cancel() }
            self.lock.withLock { self.activeTasks.removeAll() }
        }
        await enforcer.start()
    }

    /// Update settings provider for TTL checks in the enforcer.
    public func configureEnforcerSettings(_ provider: @escaping @Sendable (String) -> ModelSettings?) async {
        self.settingsProvider = provider
        await memoryEnforcer?.updateSettingsProvider(provider)
    }

    public func saveSession(_ sessionId: String) async throws {
        try await sessionManager.saveSession(sessionId)
    }

    public func hasCachedSession(_ sessionId: String) -> Bool {
        FileManager.default.fileExists(atPath: sessionManager.cacheURL(for: sessionId).path)
    }

    public func forkSession(from sourceId: String, into targetId: String, modelId: String) async throws {
        guard let container = getContainer(for: modelId),
              let mlxContainer = container.mlxContainer else {
            throw NovaMLXError.modelNotFound(modelId)
        }
        try await sessionManager.fork(
            from: sourceId,
            into: targetId,
            mlxContainer: mlxContainer,
            kvBits: container.config.kvBits,
            kvGroupSize: container.config.kvGroupSize
        )
    }

    public func generateWithSession(
        _ request: InferenceRequest,
        sessionId: String
    ) async throws -> InferenceResult {
        guard let container = getContainer(for: request.model),
              let mlxContainer = container.mlxContainer else {
            throw NovaMLXError.modelNotFound(request.model)
        }

        let sessionMessages = try promptMessages(for: request)
        let lastUserMessage = sessionMessages.last(where: { $0.role == .user })?.content ?? ""
        let systemPrompt = sessionMessages.first(where: { $0.role == .system })?.content

        let estimatedPromptTokens = tokenizeMessages(sessionMessages, tokenizer: container.tokenizer ?? Tokenizer(encode: { _ in [] }, decode: { _ in "" }, eosToken: nil, eosTokenId: nil)).count
        let maxTokens = try outputTokenBudget(
            request: request, config: container.config, promptTokens: estimatedPromptTokens)
        try await preflightCheck(modelId: request.model, promptTokens: estimatedPromptTokens, maxTokens: maxTokens)

        let sessionParams = buildGenerateParameters(
            request: request, config: container.config, settings: settingsProvider?(request.model),
            outputBudget: maxTokens)
        var sessionContext: [String: any Sendable] = [:]
        sessionContext["enable_thinking"] = request.enableThinking ?? false
        sessionContext["preserve_thinking"] = request.preserveThinking ?? false

        let sessionBox = sessionManager.getOrCreate(
            sessionId: sessionId,
            mlxContainer: mlxContainer,
            modelId: request.model,
            systemPrompt: systemPrompt,
            kvBits: sessionParams.kvBits,
            kvGroupSize: sessionParams.kvGroupSize,
            generateParameters: sessionParams,
            additionalContext: sessionContext,
            persistToDisk: ChatSessionManager.persistToDisk(
                hasLinearAttention: container.config.hasLinearAttention)
        )

        // Report live activity (session path uses the engine VLM/non-VLM kind).
        let sessionKind: InferenceKind = container.config.modelType == .vlm ? .vlm : .llm
        metricsStore.reportActivity(model: request.model, kind: sessionKind, speed: 0, unit: "tok/s")
        defer { metricsStore.clearActivity(forModel: request.model) }

        let startTime = Date()
        var generatedText = ""
        var promptTokens = 0
        var completionTokens = 0
        var finishReason: FinishReason = .stop
        var collectedToolCalls: [ToolCallResult] = []

        let stream = sessionBox.streamDetails(to: lastUserMessage)
        for try await generation in stream {
            switch generation {
            case .chunk(let text):
                generatedText += text
            case .info(let info):
                promptTokens = info.promptTokenCount
                completionTokens = info.generationTokenCount
                if info.cachedPromptTokenCount > 0 {
                    NovaMLXLog.info(
                        "ChatSession \(sessionId): prefill=\(info.promptTokenCount) cached=\(info.cachedPromptTokenCount) efficiency=\(String(format: "%.2f", info.cacheEfficiency))"
                    )
                }
                if case .length = info.stopReason { finishReason = .length }
            case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                collectedToolCalls.append(tcResult)
                finishReason = .toolCalls
            case .rejectedToolCall:
                break
            }
        }

        let elapsed = Date().timeIntervalSince(startTime)
        let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0

        lock.withLock {
            totalRequests += 1
            totalTokensGenerated += UInt64(completionTokens)
            totalInferenceTime += elapsed
        }

        metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)
        RequestLogStore.shared.finish(
            request: request, model: request.model,
            kind: sessionKind, tps: tps, promptTokens: promptTokens,
            completionTokens: completionTokens, durationMs: elapsed * 1000,
            finishReason: finishReason.rawValue)

        return InferenceResult(
            id: request.id, model: request.model, text: Self.scrubControlTokens(Self.trimControlTokens(generatedText, patterns: Self.controlTokensForModel(modelId: request.model))),
            toolCalls: collectedToolCalls.isEmpty ? nil : collectedToolCalls,
            tokensPerSecond: tps, promptTokens: promptTokens,
            completionTokens: completionTokens, finishReason: finishReason
        )
    }

    public func streamWithSession(
        _ request: InferenceRequest,
        sessionId: String
    ) -> AsyncThrowingStream<Token, Error> {
        AsyncThrowingStream { continuation in
            let engine = self

            let task = Task(executorPreference: MLXGPUExecutor.shared) {
                await MLXGPUExecutor.shared.resumeOnPinnedThread()
                do {
                    guard let container = engine.getContainer(for: request.model),
                          let mlxContainer = container.mlxContainer else {
                        throw NovaMLXError.modelNotFound(request.model)
                    }

                    let sessionMessages = try engine.promptMessages(for: request)
                    let lastUserMessage = sessionMessages.last(where: { $0.role == .user })?.content ?? ""
                    let systemPrompt = sessionMessages.first(where: { $0.role == .system })?.content

                    let estimatedPromptTokens = engine.tokenizeMessages(sessionMessages, tokenizer: container.tokenizer ?? Tokenizer(encode: { _ in [] }, decode: { _ in "" }, eosToken: nil, eosTokenId: nil)).count
                    let maxTokens = try engine.outputTokenBudget(
                        request: request, config: container.config, promptTokens: estimatedPromptTokens)
                    try await engine.preflightCheck(modelId: request.model, promptTokens: estimatedPromptTokens, maxTokens: maxTokens)

                    let sessionParams = engine.buildGenerateParameters(
                        request: request, config: container.config,
                        settings: engine.settingsProvider?(request.model),
                        outputBudget: maxTokens)
                    var sessionContext: [String: any Sendable] = [:]
                    sessionContext["enable_thinking"] = request.enableThinking ?? false
                    sessionContext["preserve_thinking"] = request.preserveThinking ?? false

                    let sessionBox = engine.sessionManager.getOrCreate(
                        sessionId: sessionId,
                        mlxContainer: mlxContainer,
                        modelId: request.model,
                        systemPrompt: systemPrompt,
                        kvBits: sessionParams.kvBits,
                        kvGroupSize: sessionParams.kvGroupSize,
                        generateParameters: sessionParams,
                        additionalContext: sessionContext,
                        persistToDisk: ChatSessionManager.persistToDisk(
                            hasLinearAttention: container.config.hasLinearAttention)
                    )

                    let startTime = Date()
                    var finishReason: FinishReason = .stop
                    var completionTokens = 0
                    var streamAccumulated = ""
                    var streamYieldedCount = 0
                    let controlPatterns = Self.controlTokensForModel(modelId: request.model)

                    var promptTokens = estimatedPromptTokens
                    let isHarmonyModel = container.identifier.family == .gptOss
                    var currentHarmonyChannel: String? = nil
                    let stream = sessionBox.streamDetails(to: lastUserMessage)
                    for try await generation in stream {
                        if Task.isCancelled { break }
                        switch generation {
                        case .chunk(let text):
                            let (rawText, shouldStop) = Self.filterControlInChunk(text, accumulated: &streamAccumulated, yieldedCount: &streamYieldedCount, patterns: controlPatterns)
                            let cleanText = Self.scrubControlTokens(rawText)
                            if !cleanText.isEmpty {
                                completionTokens += 1
                                var channels: [HarmonyChannel]? = nil
                                if isHarmonyModel {
                                    if let detectedChannel = Self.detectHarmonyChannel(in: streamAccumulated) {
                                        if detectedChannel != currentHarmonyChannel {
                                            currentHarmonyChannel = detectedChannel
                                        }
                                    }
                                    if let ch = currentHarmonyChannel {
                                        channels = [HarmonyChannel(channel: ch, text: cleanText)]
                                    }
                                }
                                continuation.yield(Token(id: 0, text: cleanText, channels: channels))
                            }
                            if shouldStop { break }
                        case .info(let info):
                            promptTokens = info.promptTokenCount
                            completionTokens = info.generationTokenCount
                            if info.cachedPromptTokenCount > 0 {
                                NovaMLXLog.info(
                                    "ChatSession \(sessionId): prefill=\(info.promptTokenCount) cached=\(info.cachedPromptTokenCount) efficiency=\(String(format: "%.2f", info.cacheEfficiency))"
                                )
                            }
                            if case .length = info.stopReason { finishReason = .length }
                        case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                continuation.yield(Token(id: 0, text: "", toolCall: tcResult))
                        case .rejectedToolCall:
                            break
                        }
                    }

                    let elapsed = Date().timeIntervalSince(startTime)
                    engine.lock.withLock {
                        engine.totalRequests += 1
                        engine.totalTokensGenerated += UInt64(completionTokens)
                        engine.totalInferenceTime += elapsed
                    }

                    engine.metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)

                    let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0
                    RequestLogStore.shared.finish(
                        request: request, model: request.model,
                        kind: .llm,
                        tps: tps, promptTokens: promptTokens,
                        completionTokens: completionTokens, durationMs: elapsed * 1000,
                        finishReason: finishReason.rawValue)

                    continuation.yield(Token(id: 0, text: "", finishReason: finishReason, promptTokens: promptTokens))
                    continuation.finish()
                } catch {
                    RequestLogStore.shared.finish(
                        model: request.model,
                        kind: .llm,
                        status: .error,
                        tps: 0, promptTokens: 0,
                        completionTokens: 0, durationMs: 0,
                        error: error.localizedDescription,
                        requestId: request.httpRequestId)
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in
                task.cancel()
            }
        }
    }

    public var metrics: EngineMetrics {
        lock.withLock {
            EngineMetrics(
                totalRequests: totalRequests,
                totalTokensGenerated: totalTokensGenerated,
                totalInferenceTime: totalInferenceTime,
                averageTokensPerSecond: totalInferenceTime > 0 ? Double(totalTokensGenerated) / totalInferenceTime : 0,
                activeRequests: activeCount
            )
        }
    }

    public func resetSessionMetrics() {
        lock.withLock {
            totalRequests = 0
            totalTokensGenerated = 0
            totalInferenceTime = 0
        }
    }

    public func generateWithProcessor(
        _ request: InferenceRequest
    ) async throws -> InferenceResult {
        guard let container = getContainer(for: request.model) else {
            throw NovaMLXError.modelNotFound(request.model)
        }
        guard let mlxContainer = container.mlxContainer else {
            throw NovaMLXError.inferenceFailed("Model not loaded")
        }
        guard let tokenizer = container.tokenizer else {
            throw NovaMLXError.inferenceFailed("Tokenizer not available for \(request.model)")
        }

        let sharedMaskBuilder = await tokenMaskBuilderCache.builder(
            for: request.model, tokenizer: tokenizer
        )
        let modelConfig = await mlxContainer.configuration
        // Build full EOS set: tokenizer primary + model config extras (e.g. Qwen3.6 has [248046, 248044])
        // §2.9: defensive family-canonical injection on top of the upstream set.
        var allEosIds = Set<Int>()
        if let eosId = tokenizer.eosTokenId { allEosIds.insert(eosId) }
        allEosIds = allEosIds.union(Self.defensiveEosTokenIds(for: modelConfig, container: container))

        let grammarProcessor: any LogitProcessor
        if let schema = request.jsonSchemaDef {
            grammarProcessor = SchemaGuidedProcessor(
                schema: schema, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder, allEosTokenIds: allEosIds
            )
        } else if let pattern = request.regexPattern {
            grammarProcessor = try RegexLogitProcessor(
                pattern: pattern, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder
            )
        } else if let grammar = request.gbnfGrammar {
            grammarProcessor = try GBNFLogitProcessor(
                grammar: grammar, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder
            )
        } else {
            grammarProcessor = JSONLogitProcessor(
                tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder, allEosTokenIds: allEosIds
            )
        }
        GrammarCompileWarmup.warm(
            processor: grammarProcessor, modelId: request.model, eos: allEosIds)

        let parameters = buildGenerateParameters(request: request, config: container.config, settings: settingsProvider?(request.model))
        let penaltyProcessor = parameters.processor()

        let turnStopProc = buildTurnStopProcessor(
            modelId: request.model,
            container: container,
            tokenizer: tokenizer,
            modelConfig: modelConfig
        )

        let processor: any LogitProcessor
        if let penalty = penaltyProcessor, let tsp = turnStopProc {
            processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: penalty, turnStopProcessor: tsp)
        } else if let penalty = penaltyProcessor {
            processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: penalty)
        } else if let tsp = turnStopProc {
            processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: nil, turnStopProcessor: tsp)
        } else {
            processor = grammarProcessor
        }

        // Merge the JSON-mode instruction into the first existing system
        // message rather than appending a second one. Qwen3.5/3.6 templates
        // raise 'System message must be at the beginning.' for any system
        // message at a non-first index, and the old append produced
        // [system(original), system(json-instruction), ...] which surfaced
        // as the Jinja.TemplateException crash on json_object / json_schema
        // requests that included their own system message.
        let jsonInstruction = "You must respond with valid JSON only. Do not include any text, explanation, or markdown outside the JSON object."
        let sourceMessages = try promptMessages(for: request)
        var systemMessages = sourceMessages.filter { $0.role == .system }
        if request.responseFormat == .jsonObject {
            if var first = systemMessages.first {
                let existing = first.content ?? ""
                first = ChatMessage(
                    role: first.role,
                    content: existing.isEmpty ? jsonInstruction : existing + "\n\n" + jsonInstruction,
                    images: first.images, name: first.name,
                    toolCallId: first.toolCallId, toolCalls: first.toolCalls
                )
                systemMessages[0] = first
            } else {
                systemMessages.append(ChatMessage(role: .system, content: jsonInstruction))
            }
        }
        let allMessages = systemMessages + sourceMessages.filter { $0.role != .system }
        let mappedMessages: [Message] = allMessages.map { msg in
            // Mirror the rich mapping from `buildUserInput` so tool-call assistant
            // messages and tool-result messages preserve their `tool_calls` /
            // `tool_call_id` / `name` fields. Without this, multi-turn tool
            // conversations on the JSON-mode path lose all tool context after
            // the first round.
            var m: Message = ["role": msg.role.rawValue, "content": msg.content ?? ""]
            if let tcId = msg.toolCallId { m["tool_call_id"] = tcId }
            if let name = msg.name { m["name"] = name }
            if let tcs = msg.toolCalls {
                m["tool_calls"] = tcs.map(Self.toolCallMessageDict)
            }
            return m
        }
        // Tool definitions must be plumbed into the chat template the same way
        // `buildUserInput` does — otherwise swift-transformers receives
        // `tools=nil` and the Jinja `{%- if tools %}` branch is skipped, so the
        // model never sees tool schemas. Pre-fix: tool-using requests on the
        // JSON-mode path produced ~25-token prompts (system + user only) and
        // never invoked tools.
        let toolSpecs: [[String: any Sendable]]? = request.tools?.map { tool in
            tool.mapValues { toSendable($0) }
        }

        // Grammar/JSON mode is incompatible with thinking tokens — the JSON FSM
        // starts at .expectValue which doesn't allow < or > (thinking markers).
        // Force disable thinking so the model outputs JSON directly.
        var additionalContext: [String: any Sendable]? = nil
        var ctx: [String: any Sendable] = [:]
        ctx["enable_thinking"] = false
        if let preserveThinking = request.preserveThinking {
            ctx["preserve_thinking"] = preserveThinking
        }
        if !ctx.isEmpty { additionalContext = ctx }

        let userInput = UserInput(prompt: .messages(mappedMessages), tools: toolSpecs, additionalContext: additionalContext)
        let input = try await mlxContainer.prepare(input: userInput)

        let promptTokenCount = input.text.tokens.size
        let maxTokens = try outputTokenBudget(
            request: request, config: container.config, promptTokens: Int(promptTokenCount))
        try await preflightCheck(modelId: request.model, promptTokens: Int(promptTokenCount), maxTokens: maxTokens)

        // Use parameters.sampler() so temperature=0 returns ArgmaxSampler.
        let sampler = parameters.sampler()

        let model = await mlxContainer.perform { context in SendableBox(context.model) }
        let mlxTokenizer = await mlxContainer.tokenizer

        let iterator = try TokenIterator(
            input: input, model: model.value,
            processor: processor, sampler: sampler,
            maxTokens: maxTokens
        )

        let ticketBytesPerToken = container.kvMemoryOverride ?? container.config.kvMemoryBytesPerToken ?? 262_144
        let (stream, task) = generateTask(
            promptTokenCount: promptTokenCount,
            modelConfiguration: modelConfig,
            tokenizer: mlxTokenizer,
            iterator: iterator,
            wiredMemoryTicket: createGenerationTicket(promptTokens: Int(promptTokenCount), maxTokens: maxTokens, bytesPerToken: ticketBytesPerToken)
        )

        let startTime = Date()
        var generatedText = ""
        var completionTokens = 0
        var finishReason: FinishReason = .stop
        var collectedToolCalls: [ToolCallResult] = []

        var loggedFirstToken = false
        for await generation in stream {
            switch generation {
            case .chunk(let text):
                if !loggedFirstToken {
                    loggedFirstToken = true
                    // Prefill + first decode step. A cold first request after idle
                    // can spend minutes here re-reading weight pages the OS evicted
                    // (unwired model); this line makes that visible per request.
                    let ttft = Date().timeIntervalSince(startTime)
                    NovaMLXLog.info(
                        "[Engine] first token after \(String(format: "%.2f", ttft))s "
                            + "(prompt \(promptTokenCount) tok) [\(request.model)] "
                            + "wired=\(container.wiredReservationTicket != nil) "
                            + "mlxActive=\(Memory.activeMemory / 1_048_576)MB"
                    )
                }
                generatedText += text
                completionTokens += 1
            case .info(let info):
                completionTokens = info.generationTokenCount
                if case .length = info.stopReason { finishReason = .length }
            case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                collectedToolCalls.append(tcResult)
                finishReason = .toolCalls
            case .rejectedToolCall:
                break
            }
        }
        _ = task

        deferredClearCache()

        let elapsed = Date().timeIntervalSince(startTime)
        let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0

        lock.withLock {
            totalRequests += 1
            totalTokensGenerated += UInt64(completionTokens)
            totalInferenceTime += elapsed
        }

        metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)
        let procKind: InferenceKind = container.config.modelType == .vlm ? .vlm : .llm
        RequestLogStore.shared.finish(
            request: request, model: request.model,
            kind: procKind, tps: tps, promptTokens: Int(promptTokenCount),
            completionTokens: completionTokens, durationMs: elapsed * 1000,
            finishReason: finishReason.rawValue)

        return InferenceResult(
            id: request.id, model: request.model, text: Self.scrubControlTokens(Self.trimControlTokens(generatedText, patterns: Self.controlTokensForModel(modelId: request.model))),
            toolCalls: collectedToolCalls.isEmpty ? nil : collectedToolCalls,
            tokensPerSecond: tps, promptTokens: promptTokenCount,
            completionTokens: completionTokens, finishReason: finishReason
        )
    }

    public func streamWithProcessor(
        _ request: InferenceRequest
    ) -> AsyncThrowingStream<Token, Error> {
        AsyncThrowingStream { continuation in
            let engine = self

            let task = Task(executorPreference: MLXGPUExecutor.shared) {
                await MLXGPUExecutor.shared.resumeOnPinnedThread()
                do {
                    guard let container = engine.getContainer(for: request.model),
                          let mlxContainer = container.mlxContainer else {
                        throw NovaMLXError.modelNotFound(request.model)
                    }
                    guard let tokenizer = container.tokenizer else {
                        throw NovaMLXError.inferenceFailed("Tokenizer not available for \(request.model)")
                    }

                    let sharedMaskBuilder = await engine.tokenMaskBuilderCache.builder(
                        for: request.model, tokenizer: tokenizer
                    )
                    let modelConfig = await mlxContainer.configuration
                    // Build full EOS set (see generateWithProcessor for rationale).
                    // §2.9: defensive family-canonical injection on top of the upstream set.
                    var allEosIds = Set<Int>()
                    if let eosId = tokenizer.eosTokenId { allEosIds.insert(eosId) }
                    allEosIds = allEosIds.union(MLXEngine.defensiveEosTokenIds(for: modelConfig, container: container))

                    let grammarProcessor: any LogitProcessor
                    if let schema = request.jsonSchemaDef {
                        grammarProcessor = SchemaGuidedProcessor(
                            schema: schema, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder, allEosTokenIds: allEosIds
                        )
                    } else if let pattern = request.regexPattern {
                        grammarProcessor = try RegexLogitProcessor(
                            pattern: pattern, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder
                        )
                    } else if let grammar = request.gbnfGrammar {
                        grammarProcessor = try GBNFLogitProcessor(
                            grammar: grammar, tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder
                        )
                    } else {
                        grammarProcessor = JSONLogitProcessor(
                            tokenizer: tokenizer, sharedBuilder: sharedMaskBuilder, allEosTokenIds: allEosIds
                        )
                    }
                    GrammarCompileWarmup.warm(
                        processor: grammarProcessor, modelId: request.model, eos: allEosIds)

                    let parameters = engine.buildGenerateParameters(request: request, config: container.config, settings: engine.settingsProvider?(request.model))
                    let penaltyProc = parameters.processor()

                    let turnStopProc = engine.buildTurnStopProcessor(
                        modelId: request.model,
                        container: container,
                        tokenizer: tokenizer,
                        modelConfig: modelConfig
                    )

                    let processor: any LogitProcessor
                    if let penalty = penaltyProc, let tsp = turnStopProc {
                        processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: penalty, turnStopProcessor: tsp)
                    } else if let penalty = penaltyProc {
                        processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: penalty)
                    } else if let tsp = turnStopProc {
                        processor = ComposedLogitProcessor(grammarProcessor: grammarProcessor, penaltyProcessor: nil, turnStopProcessor: tsp)
                    } else {
                        processor = grammarProcessor
                    }

                    // Merge the JSON-mode instruction into the first existing
                    // system message rather than appending a second one — see
                    // generateWithProcessor for the full rationale. Appending
                    // here crashed Qwen3.5/3.6 templates with
                    // 'System message must be at the beginning.' on requests
                    // that already carried their own system message.
                    let jsonInstruction = "You must respond with valid JSON only. Do not include any text, explanation, or markdown outside the JSON object."
                    let sourceMessages = try engine.promptMessages(for: request)
                    var systemMessages = sourceMessages.filter { $0.role == .system }
                    if request.responseFormat == .jsonObject {
                        if var first = systemMessages.first {
                            let existing = first.content ?? ""
                            first = ChatMessage(
                                role: first.role,
                                content: existing.isEmpty ? jsonInstruction : existing + "\n\n" + jsonInstruction,
                                images: first.images, name: first.name,
                                toolCallId: first.toolCallId, toolCalls: first.toolCalls
                            )
                            systemMessages[0] = first
                        } else {
                            systemMessages.append(ChatMessage(role: .system, content: jsonInstruction))
                        }
                    }
                    let allMessages = systemMessages + sourceMessages.filter { $0.role != .system }
                    let mappedMessages: [Message] = allMessages.map { msg in
                        // See generateWithProcessor for rationale — preserve
                        // tool_calls / tool_call_id / name across the JSON-mode
                        // streaming path.
                        var m: Message = ["role": msg.role.rawValue, "content": msg.content ?? ""]
                        if let tcId = msg.toolCallId { m["tool_call_id"] = tcId }
                        if let name = msg.name { m["name"] = name }
                        if let tcs = msg.toolCalls {
                            m["tool_calls"] = tcs.map(Self.toolCallMessageDict)
                        }
                        return m
                    }
                    // Plumb tools into the chat template (see generateWithProcessor).
                    let toolSpecs: [[String: any Sendable]]? = request.tools?.map { tool in
                        tool.mapValues { engine.toSendable($0) }
                    }

                    // Grammar/JSON mode — force disable thinking (see generateWithProcessor)
                    var additionalContext: [String: any Sendable]? = nil
                    var ctx: [String: any Sendable] = [:]
                    ctx["enable_thinking"] = false
                    if let preserveThinking = request.preserveThinking {
                        ctx["preserve_thinking"] = preserveThinking
                    }
                    if !ctx.isEmpty { additionalContext = ctx }

                    let userInput = UserInput(prompt: .messages(mappedMessages), tools: toolSpecs, additionalContext: additionalContext)
                    let input = try await mlxContainer.prepare(input: userInput)
                    let promptTokenCount = input.text.tokens.size
                    let maxTokens = try engine.outputTokenBudget(
                        request: request, config: container.config, promptTokens: Int(promptTokenCount))
                    try await engine.preflightCheck(modelId: request.model, promptTokens: Int(promptTokenCount), maxTokens: maxTokens)

                    let sampler = parameters.sampler()

                    let model = await mlxContainer.perform { context in SendableBox(context.model) }
                    let mlxTokenizer = await mlxContainer.tokenizer

                    let iterator = try TokenIterator(
                        input: input, model: model.value,
                        processor: processor, sampler: sampler,
                        maxTokens: maxTokens
                    )

                    let sessionBytesPerToken = container.kvMemoryOverride ?? container.config.kvMemoryBytesPerToken ?? 262_144
                    let (stream, genTask) = generateTask(
                        promptTokenCount: promptTokenCount,
                        modelConfiguration: modelConfig,
                        tokenizer: mlxTokenizer,
                        iterator: iterator,
                        wiredMemoryTicket: engine.createGenerationTicket(promptTokens: Int(promptTokenCount), maxTokens: maxTokens, bytesPerToken: sessionBytesPerToken)
                    )

                    let startTime = Date()
                    var finishReason: FinishReason = .stop
                    var completionTokens = 0
                    var streamAccumulated = ""
                    var streamYieldedCount = 0
                    let controlPatterns = Self.controlTokensForModel(modelId: request.model)

                    for await generation in stream {
                        if Task.isCancelled { break }
                        switch generation {
                        case .chunk(let text):
                            let (rawText, shouldStop) = Self.filterControlInChunk(text, accumulated: &streamAccumulated, yieldedCount: &streamYieldedCount, patterns: controlPatterns)
                            let cleanText = Self.scrubControlTokens(rawText)
                            if !cleanText.isEmpty {
                                completionTokens += 1
                                continuation.yield(Token(id: 0, text: cleanText))
                            }
                            if shouldStop { break }
                        case .info(let info):
                            completionTokens = info.generationTokenCount
                            if case .length = info.stopReason { finishReason = .length }
                        case .toolCall(let tc):
                let argsData = try? JSONSerialization.data(withJSONObject: tc.function.arguments.mapValues { $0.anyValue }, options: [])
                let tcResult = ToolCallResult(
                    id: "call_\(UUID().uuidString.prefix(8).lowercased())",
                    functionName: tc.function.name,
                    arguments: argsData.map { String(decoding: $0, as: UTF8.self) } ?? "{}"
                )
                continuation.yield(Token(id: 0, text: "", toolCall: tcResult))
                        case .rejectedToolCall:
                            break
                        }
                    }
                    _ = genTask

                    let elapsed = Date().timeIntervalSince(startTime)
                    engine.lock.withLock {
                        engine.totalRequests += 1
                        engine.totalTokensGenerated += UInt64(completionTokens)
                        engine.totalInferenceTime += elapsed
                    }

                    engine.metricsStore.recordRequest(model: request.model, tokens: UInt64(completionTokens), inferenceTime: elapsed)

                    let tps = completionTokens > 0 ? Double(completionTokens) / elapsed : 0
                    let procStreamKind: InferenceKind = container.config.modelType == .vlm ? .vlm : .llm
                    RequestLogStore.shared.finish(
                        request: request, model: request.model,
                        kind: procStreamKind,
                        tps: tps, promptTokens: Int(promptTokenCount),
                        completionTokens: completionTokens, durationMs: elapsed * 1000,
                        finishReason: finishReason.rawValue)

                    self.deferredClearCache()

                    continuation.yield(Token(id: 0, text: "", finishReason: finishReason, promptTokens: Int(promptTokenCount)))
                    continuation.finish()
                } catch {
                    RequestLogStore.shared.finish(
                        model: request.model,
                        kind: .llm,
                        status: .error,
                        tps: 0, promptTokens: 0,
                        completionTokens: 0, durationMs: 0,
                        error: error.localizedDescription,
                        requestId: request.httpRequestId)
                    continuation.finish(throwing: error)
                }
            }

            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

public struct EngineMetrics: Sendable {
    public let totalRequests: UInt64
    public let totalTokensGenerated: UInt64
    public let totalInferenceTime: TimeInterval
    public let averageTokensPerSecond: Double
    public let activeRequests: Int

    public init(totalRequests: UInt64 = 0, totalTokensGenerated: UInt64 = 0, totalInferenceTime: TimeInterval = 0, averageTokensPerSecond: Double = 0, activeRequests: Int = 0) {
        self.totalRequests = totalRequests
        self.totalTokensGenerated = totalTokensGenerated
        self.totalInferenceTime = totalInferenceTime
        self.averageTokensPerSecond = averageTokensPerSecond
        self.activeRequests = activeRequests
    }
}

// MARK: - VLM Token Iterators

/// Wrapper to capture non-Sendable LogitSampler in @Sendable closures
private final class SamplerBox: @unchecked Sendable {
    let value: any LogitSampler
    init(_ value: any LogitSampler) { self.value = value }
}

/// Wrapper to capture non-Sendable LogitProcessor in @Sendable closures
private final class ProcessorBox: @unchecked Sendable {
    var value: (any LogitProcessor)?
    init(_ value: (any LogitProcessor)?) { self.value = value }
}

/// Wrapper for Set<Int> capture in @Sendable closures
private final class SetBox: @unchecked Sendable {
    let value: Set<Int>
    init(_ value: Set<Int>) { self.value = value }
}
