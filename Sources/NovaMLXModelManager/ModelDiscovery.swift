import Foundation
import MLXLMCommon
import NovaMLXCore
import NovaMLXUtils

public struct DiscoveredModel: Sendable {
    public let modelId: String
    public let modelPath: URL
    public let modelType: ModelType
    public let family: ModelFamily
    public let estimatedSizeBytes: UInt64
    public let architectures: [String]
    public let configModelType: String
    public let isAdapter: Bool
    public let isComplete: Bool

    public init(
        modelId: String,
        modelPath: URL,
        modelType: ModelType,
        family: ModelFamily,
        estimatedSizeBytes: UInt64,
        architectures: [String],
        configModelType: String,
        isAdapter: Bool = false,
        isComplete: Bool = true
    ) {
        self.modelId = modelId
        self.modelPath = modelPath
        self.modelType = modelType
        self.family = family
        self.estimatedSizeBytes = estimatedSizeBytes
        self.architectures = architectures
        self.configModelType = configModelType
        self.isAdapter = isAdapter
        self.isComplete = isComplete
    }
}

public final class ModelDiscovery: Sendable {
    private static let vlmArchitectures: Set<String> = [
        "LlavaForConditionalGeneration",
        "LlavaNextForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3VLForConditionalGeneration",
        "MllamaForConditionalGeneration",
        "Gemma3ForConditionalGeneration",
        "InternVLChatModel",
        "Idefics3ForConditionalGeneration",
        "PaliGemmaForConditionalGeneration",
        "Phi3VForCausalLM",
        "Pixtral",
        "MolmoForCausalLM",
        "Florence2ForConditionalGeneration",
        "Mistral3ForConditionalGeneration",
        "LlavaQwen2ForCausalLM",
        "Gemma4ForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "UnlimitedOCRForCausalLM",
    ]

    private static let vlmModelTypes: Set<String> = [
        "qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe",
        "qwen4_exp", "qwen4_moe",
        "gemma3", "llava", "llava_next", "llava-qwen2", "mllama",
        "idefics3", "internvl_chat", "phi3_v", "paligemma", "mistral3",
        "gemma4",
        "pixtral", "molmo", "multi_modality", "florence2", "minicpmv",
        "phi4_siglip", "phi4mm", "deepseek_vl2",
        "unlimited_ocr", "unlimited-ocr",
    ]

    private static let embeddingArchitectures: Set<String> = [
        "BertModel", "BertForMaskedLM",
        "XLMRobertaModel", "XLMRobertaForMaskedLM",
        "ModernBertModel", "ModernBertForMaskedLM",
        "Qwen3ForTextEmbedding",
        "SiglipModel", "SiglipVisionModel", "SiglipTextModel",
        "NomicBertModel",
    ]

    private static let embeddingModelTypes: Set<String> = [
        "bert", "xlm-roberta", "xlm_roberta", "modernbert",
        "siglip", "colqwen2_5", "lfm2", "nomic_bert",
        "jina_embeddings_v3",
    ]

    private static let audioArchitectures: Set<String> = [
        "WhisperForConditionalGeneration",
        "Qwen3ASRForConditionalGeneration",
        "Qwen3TTSForConditionalGeneration",
    ]

    private static let audioModelTypes: Set<String> = [
        "whisper",
        "qwen3_asr",
        "qwen3_tts",
        "dots_tts",
    ]

    private static let imageArchitectures: Set<String> = [
        "StableDiffusionXLPipeline",
        "StableDiffusionPipeline",
        "UNet2DConditionModel",
        "FluxPipeline",
        "FluxTransformer2DModel",
        "Flux2Pipeline",
        "Flux2Transformer2DModel",
        "ZImagePipeline",
        "ZImageTransformer2DModel",
        "QwenImagePipeline",
        "QwenImageTransformer2DModel",
        "QwenImage21Pipeline",
        "QwenImage21Transformer2DModel",
        "MOSSImagePipeline",
        "MOSSImageTransformer",
        "BiRefNet",
    ]

    private static let imageModelTypes: Set<String> = [
        "stable-diffusion-xl",
        "stable-diffusion",
        "flux",
        "flux2",
        "flux_2",
        "z_image",
        "zimage",
        "qwen_image",
        "qwenimage",
        "moss_image",
        "mossimage",
        "birefnet",
    ]

    private static let familyByModelType: [String: ModelFamily] = [
        "llama": .llama, "llama2": .llama, "llama3": .llama,
        "mistral": .mistral, "mixtral": .mistral,
        "phi": .phi, "phi3": .phi, "phi3_v": .phi, "phi4mm": .phi,
        "qwen2": .qwen, "qwen2_vl": .qwen, "qwen2_5_vl": .qwen, "qwen3": .qwen, "qwen3_vl": .qwen,
        "qwen3_5": .qwen, "qwen3_5_moe": .qwen, "qwen3_5_mtp": .qwen,
        "qwen4_exp": .qwen, "qwen4_exp_text": .qwen, "qwen4_moe": .qwen, "qwen4_moe_text": .qwen,
        "gemma": .gemma, "gemma2": .gemma, "gemma3": .gemma, "gemma4": .gemma, "gemma3_text": .gemma, "gemma3n": .gemma, "gemma4_text": .gemma,
        "starcoder2": .starcoder,
        "bailing_moe": .bailing, "bailing_hybrid": .bailing,
        "deepseek_v3": .deepseek, "deepseek_v4": .deepseek, "deepseek_v41": .deepseek,
        "glm5_next": .glm, "glm5_next_text": .glm,
        "nemotron_h": .nemotron, "nemotron_h_puzzle": .nemotron,
        "hy_v4": .hunyuan, "hunyuan_v1_dense": .hunyuan,
        "gpt_oss": .gptOss,
        "flint": .flint,
        "whisper": .whisper,
        "qwen3_asr": .qwen3Asr,
        "qwen3_tts": .qwen3Tts,
        "dots_tts": .dotsTts,
        "stable-diffusion": .stableDiffusion, "stable_diffusion": .stableDiffusion,
        "stable-diffusion-xl": .stableDiffusion, "stable_diffusion_xl": .stableDiffusion,
        "flux": .flux,
        "flux2": .flux2, "flux_2": .flux2,
        "z_image": .zImage, "zimage": .zImage,
        "qwen_image": .qwenImage, "qwenimage": .qwenImage,
        "qwen_image_21": .qwenImage21, "qwenimage21": .qwenImage21,
        "moss_image": .mossImage, "mossimage": .mossImage,
        "birefnet": .biRefNet,
    ]

    private static let familyByArchitecture: [String: ModelFamily] = [
        "LlamaForCausalLM": .llama,
        "MistralForCausalLM": .mistral,
        "MixtralForCausalLM": .mistral,
        "Phi3ForCausalLM": .phi,
        "Phi3VForCausalLM": .phi,
        "Qwen2ForCausalLM": .qwen,
        "Qwen2VLForConditionalGeneration": .qwen,
        "Qwen2_5_VLForConditionalGeneration": .qwen,
        "Gemma2ForCausalLM": .gemma,
        "Gemma3ForConditionalGeneration": .gemma,
        "Gemma4ForConditionalGeneration": .gemma,
        "GptOssForCausalLM": .gptOss,
        "FlintForCausalLM": .flint,
        "DeepseekV4ForCausalLM": .deepseek,
        "DeepseekV41ForCausalLM": .deepseek,
        "Glm5NextForConditionalGeneration": .glm,
        "NemotronHForCausalLM": .nemotron,
        "NemotronHPuzzleForCausalLM": .nemotron,
        "HYV4ForCausalLM": .hunyuan, "HunYuanDenseV1ForCausalLM": .hunyuan,
        "Qwen4ExpForConditionalGeneration": .qwen,
        "Qwen4MoeForConditionalGeneration": .qwen,
        "Qwen3ASRForConditionalGeneration": .qwen3Asr,
        "Qwen3TTSForConditionalGeneration": .qwen3Tts,
        "DotsTTSForConditionalGeneration": .dotsTts,
        "FluxTransformer2DModel": .flux,
        "FluxPipeline": .flux,
        "Flux2Transformer2DModel": .flux2,
        "Flux2Pipeline": .flux2,
        "ZImageTransformer2DModel": .zImage,
        "ZImagePipeline": .zImage,
        "QwenImageTransformer2DModel": .qwenImage,
        "QwenImagePipeline": .qwenImage,
        "QwenImage21Transformer2DModel": .qwenImage21,
        "QwenImage21Pipeline": .qwenImage21,
        "MOSSImageTransformer": .mossImage,
        "MOSSImagePipeline": .mossImage,
        "BiRefNet": .biRefNet,
    ]

    public init() {}

    public func discover(in directory: URL) -> [DiscoveredModel] {
        var models: [DiscoveredModel] = []
        let fm = FileManager.default

        guard let contents = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isDirectoryKey]) else {
            return models
        }

        for subdir in contents.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            guard subdir.directoryExists, !subdir.lastPathComponent.hasPrefix(".") else { continue }
            let configPath = subdir.appendingPathComponent("config.json")

            if Self.isLayaDirectory(subdir) {
                if let model = registerLaya(at: subdir, id: subdir.lastPathComponent) {
                    models.append(model)
                }
            } else if Self.isHunyuan3DDirectory(subdir) {
                if let model = registerHunyuan3D(at: subdir, id: subdir.lastPathComponent) {
                    models.append(model)
                }
            } else if Self.isQwen21TurboDirectory(subdir) {
                if let model = registerQwen21Turbo(at: subdir, id: subdir.lastPathComponent) {
                    models.append(model)
                }
            } else if configPath.fileExists || NovaMLXUtils.hasGGUFWeights(in: subdir) {
                let adapterConfigPath = subdir.appendingPathComponent("adapter_config.json")
                let adapterWeightsPath = subdir.appendingPathComponent("adapters.safetensors")
                if adapterConfigPath.fileExists && adapterWeightsPath.fileExists {
                    if let model = registerModel(at: subdir, id: subdir.lastPathComponent, isAdapter: true) {
                        models.append(model)
                    }
                } else {
                    if let model = registerModel(at: subdir, id: subdir.lastPathComponent) {
                        models.append(model)
                    }
                }
            } else {
                guard let children = try? fm.contentsOfDirectory(at: subdir, includingPropertiesForKeys: [.isDirectoryKey]) else { continue }
                for child in children.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                    guard child.directoryExists, !child.lastPathComponent.hasPrefix(".") else { continue }
                    let childConfig = child.appendingPathComponent("config.json")
                    let unetConfig = child.appendingPathComponent("unet/config.json")
                    let fluxTransformerConfig = child.appendingPathComponent("transformer/config.json")
                    if Self.isLayaDirectory(child) {
                        let orgPrefix = subdir.lastPathComponent
                        let modelId = "\(orgPrefix)/\(child.lastPathComponent)"
                        if let model = registerLaya(at: child, id: modelId) {
                            models.append(model)
                        }
                        continue
                    }
                    if Self.isHunyuan3DDirectory(child) {
                        let modelId = "\(subdir.lastPathComponent)/\(child.lastPathComponent)"
                        if let model = registerHunyuan3D(at: child, id: modelId) {
                            models.append(model)
                        }
                        continue
                    }
                    if Self.isQwen21TurboDirectory(child) {
                        let modelId = "\(subdir.lastPathComponent)/\(child.lastPathComponent)"
                        if let model = registerQwen21Turbo(at: child, id: modelId) {
                            models.append(model)
                        }
                        continue
                    }
                    guard childConfig.fileExists || unetConfig.fileExists || fluxTransformerConfig.fileExists
                        || NovaMLXUtils.hasGGUFWeights(in: child) else { continue }
                    let adapterConfigPath = child.appendingPathComponent("adapter_config.json")
                    let adapterWeightsPath = child.appendingPathComponent("adapters.safetensors")
                    let isAdapter = adapterConfigPath.fileExists && adapterWeightsPath.fileExists

                    let orgPrefix = subdir.lastPathComponent
                    let modelId = "\(orgPrefix)/\(child.lastPathComponent)"
                    if let model = registerModel(at: child, id: modelId, isAdapter: isAdapter) {
                        models.append(model)
                    }
                }
            }
        }

        if models.isEmpty {
            let rootConfig = directory.appendingPathComponent("config.json")
            if rootConfig.fileExists || NovaMLXUtils.hasGGUFWeights(in: directory) {
                if let model = registerModel(at: directory, id: directory.lastPathComponent) {
                    models.append(model)
                }
            }
        }

        return models
    }

    private func registerModel(at path: URL, id: String, isAdapter: Bool = false) -> DiscoveredModel? {
        let configPath = path.appendingPathComponent("config.json")

        // Diffusers-format models (SDXL-Turbo, etc.) have no root config.json
        // but have unet/config.json. Create a synthetic config for them.
        // FLUX models have transformer/config.json + vae/ instead.
        if !configPath.fileExists {
            let unetConfig = path.appendingPathComponent("unet/config.json")
            if unetConfig.fileExists {
                return registerDiffusersModel(at: path, id: id)
            }
            let transformerConfig = path.appendingPathComponent("transformer/config.json")
            let vaeDir = path.appendingPathComponent("vae")
            if transformerConfig.fileExists && vaeDir.directoryExists {
                return registerDiffusersModel(at: path, id: id)
            }
            if NovaMLXUtils.hasGGUFWeights(in: path) {
                return registerGGUFModel(at: path, id: id)
            }
            return nil
        }

        guard let data = try? Data(contentsOf: configPath) else { return nil }

        let config: HFConfig
        do {
            config = try JSONDecoder().decode(HFConfig.self, from: data)
        } catch {
            NovaMLXLog.warning("[Discovery] Failed to parse config.json for \(id): \(error)")
            return nil
        }

        let modelType = detectModelType(config: config, path: path)
        let family = refineImageFamily(detectFamily(config: config, modelId: id), path: path, id: id)
        let size = estimateSize(at: path)
        let complete = Self.checkCompleteness(at: path, isAdapter: isAdapter)

        NovaMLXLog.info("[Discovery] Discovered \(id): type=\(modelType.rawValue), family=\(family.rawValue), archs=\(config.architectures ?? []), size=\(size.bytesFormatted), complete=\(complete)")

        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: modelType,
            family: family,
            estimatedSizeBytes: size,
            architectures: config.architectures ?? [],
            configModelType: config.modelType ?? "",
            isAdapter: isAdapter,
            isComplete: complete
        )
    }

    private func registerGGUFModel(at path: URL, id: String) -> DiscoveredModel? {
        guard let ggufURL = try? FileManager.default.contentsOfDirectory(
            at: path, includingPropertiesForKeys: nil
        ).first(where: { $0.pathExtension.lowercased() == "gguf" }) else {
            return nil
        }
        guard let gguf = try? NovaMLXUtils.GGUFFile.parse(url: ggufURL) else {
            NovaMLXLog.warning("[Discovery] Failed to parse GGUF header for \(id)")
            return nil
        }
        let hfType = NovaMLXUtils.GGUFHuggingFaceConfig.hfModelType(ggufArch: gguf.architecture ?? "llama")
        let family = detectFamily(
            config: HFConfig(architectures: nil, modelType: hfType, visionConfig: nil),
            modelId: id)
        let size = estimateSize(at: path)
        let complete = Self.checkCompleteness(at: path, isAdapter: false)
        NovaMLXLog.info(
            "[Discovery] Discovered GGUF \(id): arch=\(gguf.architecture ?? "?") type=\(hfType) family=\(family.rawValue) size=\(size.bytesFormatted) complete=\(complete)"
        )
        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: .llm,
            family: family,
            estimatedSizeBytes: size,
            architectures: [NovaMLXUtils.GGUFHuggingFaceConfig.architectureName(hfType: hfType)],
            configModelType: hfType,
            isAdapter: false,
            isComplete: complete
        )
    }

    /// Register a diffusers-format model (e.g. SDXL-Turbo) that has no root config.json.
    /// Uses unet/config.json to infer model metadata.
    private func registerDiffusersModel(at path: URL, id: String) -> DiscoveredModel? {
        let size = estimateSize(at: path)
        let modelType = detectModelType(config: HFConfig(architectures: nil, modelType: nil, visionConfig: nil), path: path)
        let family = refineImageFamily(
            detectFamily(config: HFConfig(architectures: nil, modelType: nil, visionConfig: nil), modelId: id),
            path: path,
            id: id
        )
        // Diffusers shards live in subfolders; checkCompleteness scans those
        // for in-progress .aria2/.download sidecars. A holed aria2 download is
        // non-zero bytes, so the sidecar is the only reliable incomplete signal.
        let complete = Self.checkCompleteness(at: path, isAdapter: false)

        NovaMLXLog.info("[Discovery] Discovered \(id): type=\(modelType.rawValue), family=\(family.rawValue), archs=[], size=\(size.bytesFormatted), complete=\(complete) (diffusers)")

        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: modelType,
            family: family,
            estimatedSizeBytes: size,
            architectures: [],
            configModelType: "",
            isAdapter: false,
            isComplete: complete
        )
    }

    /// Viggle ships a LoRA file and no text encoder or VAE. The v0.1 `transformer/`
    /// folder in that repo is a different student, so it must not register as a base.
    private static func isQwen21TurboDirectory(_ path: URL) -> Bool {
        guard qwen21TurboLoRA(in: path) != nil else { return false }
        let fm = FileManager.default
        if fm.fileExists(atPath: path.appendingPathComponent("vae/config.json").path) { return false }
        if fm.fileExists(atPath: path.appendingPathComponent("text_encoder/config.json").path) { return false }
        return true
    }

    private static func qwen21TurboLoRA(in path: URL) -> URL? {
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: path, includingPropertiesForKeys: [.fileSizeKey]
        ) else { return nil }
        let matches = files.filter { url in
            let name = url.lastPathComponent.lowercased()
            return name.hasSuffix(".safetensors")
                && name.contains("lora")
                && name.contains("qwen-image-2.1")
        }
        return matches.max { lhs, rhs in
            let left = (try? lhs.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            let right = (try? rhs.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            if left == right { return lhs.lastPathComponent < rhs.lastPathComponent }
            return left < right
        }
    }

    private func registerQwen21Turbo(at path: URL, id: String) -> DiscoveredModel? {
        guard let lora = Self.qwen21TurboLoRA(in: path) else { return nil }
        let fm = FileManager.default
        let size = fm.fileSize(at: lora) ?? 0
        let aria = URL(fileURLWithPath: lora.path + ".aria2")
        let complete = size > 0 && !fm.fileExists(atPath: aria.path)
        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: .image,
            family: .qwenImage21,
            estimatedSizeBytes: estimateSize(at: path),
            architectures: ["QwenImage21Pipeline"],
            configModelType: "qwen_image_21",
            isAdapter: false,
            isComplete: complete
        )
    }

    /// A model is "complete" if it has non-zero weight files.
    /// - Has at least one .safetensors file with size > 0 (or adapters.safetensors for adapters)
    /// - Or has at least one .gguf file with size > 0
    /// - No zero-byte weight files (indicates interrupted download)
    private static func checkCompleteness(at path: URL, isAdapter: Bool) -> Bool {
        let fm = FileManager.default
        // Resolve symlinks — contentsOfDirectory works on the symlink itself but
        // subsequent per-file attribute checks may use the un-resolved URL.
        let resolved = path.resolvingSymlinksInPath()

        if isAdapter {
            let adapterFile = resolved.appendingPathComponent("adapters.safetensors")
            guard let size = fm.fileSize(at: adapterFile), size > 0 else { return false }
            return true
        }

        // Check for weight files
        guard let contents = try? fm.contentsOfDirectory(at: resolved, includingPropertiesForKeys: nil) else {
            return false
        }

        // If ANY .download temp files exist, download is still in progress — not complete
        let hasTempFiles = contents.contains {
            $0.pathExtension == "download" || $0.pathExtension == "aria2"
        }
        if hasTempFiles {
            #if DEBUG
            NovaMLXLog.info("[Discovery] Incomplete model: .download temp files found in \(path.lastPathComponent)")
            #endif
            return false
        }

        var weightFiles = contents.filter {
            $0.pathExtension == "safetensors" || $0.pathExtension == "gguf"
        }

        // Diffusers / FLUX / Qwen-Image / Z-Image keep shards in subfolders.
        if weightFiles.isEmpty {
            let subdirs = ["transformer", "vae", "unet", "text_encoder", "text_encoder_2"]
            for name in subdirs {
                let child = resolved.appendingPathComponent(name)
                guard let nested = try? fm.contentsOfDirectory(
                    at: child, includingPropertiesForKeys: nil
                ) else { continue }
                // Same in-progress sidecars can sit next to the nested shards.
                // A sparse holed download is non-zero bytes, so the sidecar is
                // the only reliable "still incomplete" signal here.
                if nested.contains(where: {
                    $0.pathExtension == "download" || $0.pathExtension == "aria2"
                }) {
                    #if DEBUG
                    NovaMLXLog.info("[Discovery] Incomplete model: .download temp files found in \(path.lastPathComponent)/\(name)")
                    #endif
                    return false
                }
                weightFiles.append(contentsOf: nested.filter {
                    $0.pathExtension == "safetensors" || $0.pathExtension == "gguf"
                })
            }
        }

        // Must have at least one weight file (safetensors or gguf)
        guard !weightFiles.isEmpty else { return false }

        // All weight files must be non-zero (zero-byte = interrupted download)
        for file in weightFiles {
            guard let size = fm.fileSize(at: file), size > 0 else {
                #if DEBUG
                NovaMLXLog.info("[Discovery] Incomplete model: zero-byte file \(file.lastPathComponent) in \(path.lastPathComponent)")
                #endif
                return false
            }
        }

        return true
    }

    private static func isLayaDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: url.appendingPathComponent("rl_agent_config.json").path)
            && fm.fileExists(atPath: url.appendingPathComponent("model.safetensors").path)
    }

    /// Hunyuan3D-2.1 MLX shape checkpoints ship a single `.safetensors` plus a
    /// `config.yaml` (depth/num_latents keys), and no `config.json` — the same
    /// special-directory situation as Laya, just sniffed by config.yaml keys.
    private static func isHunyuan3DShapeDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.appendingPathComponent("config.yaml").path),
              !fm.fileExists(atPath: url.appendingPathComponent("config.json").path)
        else { return false }
        guard let yaml = try? String(contentsOf: url.appendingPathComponent("config.yaml"), encoding: .utf8)
        else { return false }
        guard yaml.contains("depth_single_blocks") || yaml.contains("num_latents") else { return false }
        let hasWeights = (try? fm.contentsOfDirectory(atPath: url.path))?.contains {
            $0.lowercased().hasSuffix(".safetensors")
        } ?? false
        return hasWeights
    }

    /// Hunyuan3D-2.1 MLX paint weights are diffusers-layout (`unet/`, `vae/`)
    /// plus a `dinov2/` conditioner dir and no root `config.json`. The dinov2
    /// subdir is what separates them from SD-family image models.
    private static func isHunyuan3DPaintDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.appendingPathComponent("unet/config.json").path),
              fm.fileExists(atPath: url.appendingPathComponent("dinov2").appendingPathComponent("config.json").path),
              !fm.fileExists(atPath: url.appendingPathComponent("config.json").path)
        else { return false }
        return true
    }

    /// Public so the admin load path can re-sniff on disk: registry records
    /// written by older builds can carry a stale modelType, which routes the
    /// load into the LLM engine and fails on the missing config.json.
    public static func isHunyuan3DDirectory(_ url: URL) -> Bool {
        isHunyuan3DShapeDirectory(url) || isHunyuan3DPaintDirectory(url)
    }

    private func registerHunyuan3D(at path: URL, id: String) -> DiscoveredModel? {
        let size = estimateSize(at: path)
        let complete = Self.checkCompleteness(at: path, isAdapter: false)
        let slot = Self.isHunyuan3DShapeDirectory(path) ? "Hy3DShapePipeline" : "Hy3DPaintPipeline"
        NovaMLXLog.info("[Discovery] Discovered Hunyuan3D \(id) (\(slot)): size=\(size.bytesFormatted) complete=\(complete)")
        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: .threed,
            family: .hunyuan3d,
            estimatedSizeBytes: size,
            architectures: [slot],
            configModelType: "hunyuan3d",
            isAdapter: false,
            isComplete: complete
        )
    }

    private func registerLaya(at path: URL, id: String) -> DiscoveredModel? {
        let size = estimateSize(at: path)
        let complete = Self.checkCompleteness(at: path, isAdapter: false)
        NovaMLXLog.info("[Discovery] Discovered Laya \(id): size=\(size.bytesFormatted) complete=\(complete)")
        return DiscoveredModel(
            modelId: id,
            modelPath: path,
            modelType: .decision,
            family: .laya,
            estimatedSizeBytes: size,
            architectures: ["LayaDecisionModel"],
            configModelType: "laya",
            isAdapter: false,
            isComplete: complete
        )
    }

    private func detectModelType(config: HFConfig, path: URL) -> ModelType {
        if Self.isLayaDirectory(path) { return .decision }
        if Self.isHunyuan3DDirectory(path) { return .threed }
        let architectures = config.architectures ?? []
        let rawType = (config.modelType ?? "").lowercased().replacingOccurrences(of: "-", with: "_")

        // 1. Explicit VLM architectures (highest confidence — these are always multimodal)
        for arch in architectures {
            if Self.vlmArchitectures.contains(arch) { return .vlm }
        }

        // 2. Explicit VLM model_types WITH vision_config present
        if Self.vlmModelTypes.contains(rawType) && config.visionConfig != nil { return .vlm }

        // 3. Ambiguous case: vision_config exists but arch/model_type are NOT in VLM lists.
        //    This happens with text-only fine-tunes of multimodal base models (e.g. Qwen3.5 distilled).
        //    The base model's config.json may retain a vestigial vision_config section, but the
        //    actual model weights lack a vision encoder.
        //
        //    Decision heuristic: if the architecture name contains "CausalLM" or "ForCausalLM",
        //    it's a text-only model by definition (CausalLM = autoregressive language model).
        //    If it contains "ConditionalGeneration" but is NOT in vlmArchitectures, it's a
        //    text-only variant (the VLM variant would have been caught by step 1).
        //
        //    Only classify as VLM if NEITHER condition above holds — truly unknown architectures
        //    with vision_config that don't match any known pattern.
        if config.visionConfig != nil {
            let isDefinitelyLLM = architectures.contains { arch in
                arch.hasSuffix("ForCausalLM") || arch.hasSuffix("CausalLM")
            }
            if isDefinitelyLLM {
                // Text-only model that happens to have vestigial vision_config — ignore it
            } else if !rawType.isEmpty && !Self.vlmModelTypes.contains(rawType) {
                // model_type is set but NOT a known VLM type — likely a text-only variant
                // e.g. model_type="qwen3_5" with arch "Qwen3_5ForConditionalGeneration"
                // The VLM variant would have model_type="qwen3_vl" and be caught by step 2.
            } else {
                // Truly ambiguous: unknown architecture + unknown model_type + vision_config
                return .vlm
            }
        }

        for arch in architectures {
            if Self.embeddingArchitectures.contains(arch) { return .embedding }
        }

        if Self.embeddingModelTypes.contains(rawType) { return .embedding }

        // Audio detection (encoder-decoder ASR models)
        for arch in architectures {
            if Self.audioArchitectures.contains(arch) { return .audio }
        }
        if Self.audioModelTypes.contains(rawType) { return .audio }

        // Image detection (diffusion models: SDXL-Turbo, Stable Diffusion 2.1)
        // Also detect by directory structure (unet/ subdirectory present)
        for arch in architectures {
            if Self.imageArchitectures.contains(arch) { return .image }
        }
        if Self.imageModelTypes.contains(rawType) { return .image }
        // Heuristic: if unet/config.json exists in the directory, it's a diffusion model
        let unetConfig = path.appendingPathComponent("unet/config.json")
        if FileManager.default.fileExists(atPath: unetConfig.path) { return .image }
        // Heuristic: FLUX models have transformer/ + vae/ directories
        let transformerConfig = path.appendingPathComponent("transformer/config.json")
        let vaeDir = path.appendingPathComponent("vae")
        if FileManager.default.fileExists(atPath: transformerConfig.path)
            && FileManager.default.fileExists(atPath: vaeDir.path) {
            return .image
        }

        if rawType == "qwen3" || rawType == "gemma3_text" || rawType == "gemma3-text" {
            let llmArchs: Set<String> = ["Qwen3ForCausalLM", "Gemma3ForCausalLM"]
            if architectures.contains(where: { !llmArchs.contains($0) }) {
                return .embedding
            }
        }

        let dirName = path.lastPathComponent.lowercased()
        if dirName.contains("qwen3-tts") || dirName.contains("qwen3_tts") {
            return .audio
        }
        if dirName.contains("flux.2") || dirName.contains("flux2")
            || dirName.contains("flux-2") || dirName.contains("z-image")
            || dirName.contains("zimage") || dirName.contains("qwen-image")
            || dirName.contains("moss-image") || dirName.contains("moss_image")
            || dirName.contains("mossimage") {
            return .image
        }
        // Qwen3-Embedding / EmbeddingGemma checkpoints often keep a CausalLM
        // architecture string. The directory name is the reliable signal.
        if dirName.contains("embedding") || dirName.contains("-embed-")
            || dirName.contains("_embed_") || dirName.hasSuffix("-embed") {
            return .embedding
        }

        return .llm
    }

    private func detectFamily(config: HFConfig, modelId: String) -> ModelFamily {
        // Resolution order (most-specific first, with data-driven extensions overlaying built-ins):
        //   0. Image-family ids (Qwen-Image / FLUX.2 / Z-Image) before LLM "qwen"/"flux"
        //   1. ChatTemplateRegistry user/bundled extensions by model_type
        //   2. Built-in Swift familyByModelType map
        //   3. ChatTemplateRegistry by architecture
        //   4. Built-in familyByArchitecture map
        //   5. Substring match in modelId (last resort)
        //   6. .other
        //
        // Adding support for a new family without recompiling: drop entries
        // into ~/.nova/templates/registry.json under `familyDetection`.

        let idLower = modelId.lowercased()
        if MossImageSupport.matches(id: modelId) {
            return .mossImage
        }
        // Hunyuan3D checkpoints (image → mesh) before the LLM "hunyuan" substring.
        if idLower.contains("hunyuan3d") || idLower.contains("hy3d") {
            return .hunyuan3d
        }
        if QwenImage21Support.matches(id: modelId) {
            return .qwenImage21
        }
        if idLower.contains("flux.2") || idLower.contains("flux2")
            || idLower.contains("flux-2") {
            return .flux2
        }
        if idLower.contains("z-image") || idLower.contains("z_image")
            || idLower.contains("zimage") {
            return .zImage
        }
        if idLower.contains("qwen-image") || idLower.contains("qwen_image") {
            return .qwenImage
        }

        if let rawType = config.modelType {
            let normalized = rawType.lowercased().replacingOccurrences(of: "-", with: "_")

            // 1. Registry override
            if let f = ChatTemplateRegistry.shared.familyByModelType(normalized) { return f }

            // 2. Built-in
            if let family = Self.familyByModelType[normalized] { return family }

            // Prefix match against built-in (e.g. "qwen3_5" → "qwen3" → .qwen).
            // `glm4` / `glm4_moe` strip to "glm". Do not let that hit `glm5_next`:
            // GLM-4 stays on its previous family (.other unless an exact key exists).
            let baseType = normalized.components(separatedBy: CharacterSet(charactersIn: "_0123456789")).first ?? normalized
            for (key, family) in Self.familyByModelType where key.hasPrefix(baseType) {
                if baseType == "glm", key.hasPrefix("glm5") { continue }
                return family
            }
        }

        if let architectures = config.architectures {
            for arch in architectures {
                // 3. Registry override
                if let f = ChatTemplateRegistry.shared.familyByArchitecture(arch) { return f }
                // 4. Built-in
                if let family = Self.familyByArchitecture[arch] { return family }
            }
        }

        // 5. Substring match — image ids already handled above.
        if idLower.contains("qwen3-tts") || idLower.contains("qwen3_tts") { return .qwen3Tts }
        if idLower.contains("flux") { return .flux }
        if idLower.contains("llama") { return .llama }
        if idLower.contains("mistral") || idLower.contains("mixtral") { return .mistral }
        if idLower.contains("phi") { return .phi }
        if idLower.contains("qwen") { return .qwen }
        if idLower.contains("gemma") { return .gemma }
        if idLower.contains("starcoder") { return .starcoder }

        return .other
    }

    /// Qwen-Image-2.1 shares the "qwen-image" name with the 20B checkpoint. The diffusers
    /// class name is the reliable signal when the folder was renamed.
    private func refineImageFamily(_ family: ModelFamily, path: URL, id: String) -> ModelFamily {
        if MossImageSupport.matches(id: id) { return .mossImage }
        if QwenImage21Support.matches(id: id) { return .qwenImage21 }
        if let name = Self.diffusersClassName(at: path) {
            if name == "MOSSImageTransformer" || name == "MOSSImagePipeline" {
                return .mossImage
            }
            if name == "QwenImage21Transformer2DModel" || name == "QwenImage21Pipeline" {
                return .qwenImage21
            }
        }
        return family
    }

    private static func diffusersClassName(at path: URL) -> String? {
        let candidates = [
            path.appendingPathComponent("transformer/config.json"),
            path.appendingPathComponent("model_index.json"),
        ]
        for url in candidates {
            guard let data = try? Data(contentsOf: url),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let name = obj["_class_name"] as? String
            else { continue }
            return name
        }
        return nil
    }

    private func estimateSize(at url: URL) -> UInt64 {
        FileManager.default.directorySize(at: url)
    }
}

private struct HFConfig: Codable {
    let architectures: [String]?
    let modelType: String?
    let visionConfig: CodableValue?

    private enum CodingKeys: String, CodingKey {
        case architectures
        case modelType = "model_type"
        case visionConfig = "vision_config"
    }
}

private struct CodableValue: Codable {}
