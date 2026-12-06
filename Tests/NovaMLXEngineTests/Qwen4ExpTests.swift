import Testing
import Foundation
import MLX
import MLXNN
import MLXLLM
import MLXLMCommon
@testable import NovaMLXEngine
@testable import NovaMLXModelManager
import NovaMLXCore

@Suite("Qwen4-Exp / Qwen3.8-Flash-Next loader")
struct Qwen4ExpTests {

    private var tinyTextJSON: Data {
        """
        {
          "model_type": "qwen4_exp_text",
          "hidden_size": 32,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 8,
          "linear_num_value_heads": 4,
          "linear_num_key_heads": 2,
          "linear_key_head_dim": 8,
          "linear_value_head_dim": 8,
          "linear_conv_kernel_dim": 4,
          "num_experts": 2,
          "num_experts_per_tok": 1,
          "shared_expert_intermediate_size": 16,
          "moe_intermediate_size": 16,
          "vocab_size": 32,
          "max_position_embeddings": 64,
          "hc_count": 2,
          "hc_lowrank": 8,
          "full_attention_interval": 2,
          "ple_layer_ids": [1],
          "ple_embed_dim": 32,
          "ngram_size": 2,
          "heads_per_ngram": 1,
          "ngram_vocab_size_base": 11,
          "make_ngram_vocab_size_divisible_by": 4,
          "split_ngram_parts": 2,
          "indexer_n_heads": 2,
          "indexer_kv_heads": 1,
          "indexer_head_dim": 8,
          "indexer_budget": 8,
          "indexer_compress_ratio": 4,
          "eos_token_id": 0,
          "rms_norm_eps": 1e-6
        }
        """.data(using: .utf8)!
    }

    private var tinyNestedJSON: Data {
        """
        {
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "shared_expert_intermediate_size": 16,
            "moe_intermediate_size": 16,
            "vocab_size": 32,
            "max_position_embeddings": 64,
            "hc_count": 2,
            "hc_lowrank": 8,
            "full_attention_interval": 2,
            "ple_layer_ids": [],
            "ple_embed_dim": 32,
            "ngram_size": 2,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 11,
            "make_ngram_vocab_size_divisible_by": 4,
            "split_ngram_parts": 2,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "eos_token_id": 0
          }
        }
        """.data(using: .utf8)!
    }

    @Test("Per-layer ngram shard_ group size matches shards. Module path")
    func ngramQuantizationPathAlias() {
        let pl = BaseConfiguration.PerLayerQuantization(
            quantization: BaseConfiguration.Quantization(groupSize: 64, bits: 4),
            perLayerQuantization: [
                "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0":
                    .quantize(BaseConfiguration.Quantization(groupSize: 32, bits: 4))
            ]
        )
        let path =
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0"
        #expect(pl.quantization(layer: path)?.groupSize == 32)
        #expect(pl.quantization(layer: "model.layers.0.mlp.gate")?.groupSize == 64)
    }

    @Test("LLMTypeRegistry has qwen4_exp and qwen4_exp_text")
    func registryContainsTypes() async throws {
        do {
            _ = try await LLMTypeRegistry.shared.createModel(
                configuration: tinyNestedJSON, modelType: "qwen4_exp")
        } catch let error as ModelFactoryError {
            if case .unsupportedModelType(let t) = error {
                Issue.record("qwen4_exp not registered — \(t)")
            }
        }
        do {
            _ = try await LLMTypeRegistry.shared.createModel(
                configuration: tinyTextJSON, modelType: "qwen4_exp_text")
        } catch let error as ModelFactoryError {
            if case .unsupportedModelType(let t) = error {
                Issue.record("qwen4_exp_text not registered — \(t)")
            }
        }
    }

    @Test("Tiny qwen4_exp_text constructs mixed GDN/QSA caches")
    func tinyConstructsCaches() throws {
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: tinyTextJSON)
        let model = Qwen4ExpTextModel(config)
        #expect(model.kvHeads.count == 2)
        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 2)
        #expect(cache[0] is ArraysCache)
        #expect(cache[1] is QSAKVCache)
    }

    @Test("QSA-only tiny model runs a forward pass")
    func tinyQSAForward() throws {
        var json = try JSONSerialization.jsonObject(with: tinyTextJSON) as! [String: Any]
        json["num_hidden_layers"] = 1
        json["full_attention_interval"] = 1
        json["ple_layer_ids"] = [Int]()
        json["layer_types"] = ["qwen_sparse_attention"]
        let data = try JSONSerialization.data(withJSONObject: json)
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: data)
        let model = Qwen4ExpTextModel(config)
        let cache = try model.newCache(parameters: nil)
        #expect(cache.count == 1)
        #expect(cache[0] is QSAKVCache)
        let tokens = MLXArray(Array(Int32(1) ..< Int32(5))).reshaped([1, 4])
        let logits = model(tokens, cache: cache)
        eval(logits)
        #expect(logits.shape == [1, 4, config.vocabularySize])
    }

    @Test("sanitize remaps language_model prefix, conv1d, and shard keys")
    func sanitizeRemapsKeys() {
        let unsanitized = MLXArray.ones([8, 1, 4])
        let weights: [String: MLXArray] = [
            "model.language_model.layers.0.linear_attn.conv1d.weight": unsanitized,
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":
                MLXArray.ones([4, 8]),
            "vision_tower.patch_embed.proj.weight": MLXArray.ones([1]),
            "mtp.layers.0.self_attn.q_proj.weight": MLXArray.ones([1]),
            "language_model.mtp.fc_embedding.weight": MLXArray.ones([8, 8]),
        ]
        let out = Qwen4ExpModel.remapWeights(weights, layerCount: 2)
        #expect(out["vision_tower.patch_embed.proj.weight"] == nil)
        #expect(out["mtp.layers.0.self_attn.q_proj.weight"] != nil)
        #expect(out["language_model.mtp.fc_embedding.weight"] != nil)
        let convKey = "language_model.model.layers.0.linear_attn.conv1d.weight"
        #expect(out[convKey] != nil)
        #expect(out[convKey]?.dim(-1) == 1)
        #expect(out[convKey]?.shape == [8, 4, 1])
        #expect(
            out["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight"]
                != nil)
    }

    @Test("ModelDiscovery maps qwen4_exp to VLM / qwen")
    func discoveryRoutesFlashNext() throws {
        let modelId = "novamlx-test-qwen4-\(UUID().uuidString.prefix(8))"
        let modelDir = NovaMLXPaths.modelsDir.appendingPathComponent(modelId)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: modelDir) }

        let configJSON: [String: Any] = [
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "vision_config": ["model_type": "qwen4_exp"],
            "text_config": ["model_type": "qwen4_exp_text"],
        ]
        try JSONSerialization.data(withJSONObject: configJSON)
            .write(to: modelDir.appendingPathComponent("config.json"))
        try "{}".data(using: .utf8)!
            .write(to: modelDir.appendingPathComponent("tokenizer_config.json"))

        let found = ModelDiscovery().discover(in: NovaMLXPaths.modelsDir)
            .first { $0.modelId == modelId }
        #expect(found != nil)
        #expect(found?.family == .qwen)
        #expect(found?.modelType == .vlm)
        #expect(found?.configModelType == "qwen4_exp")
    }

    @Test("native MTP attaches only when mtp tensors are present")
    func nativeMtpAttachAndShapes() throws {
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: tinyTextJSON)
        let model = Qwen4ExpTextModel(config)
        #expect(model.mtpBlockSize == 0)
        #expect(model.nativeMtpAvailable == false)

        let hcHidden = config.hiddenSize * config.hcCount
        var weights: [String: MLXArray] = [
            "language_model.mtp.fc_embedding.weight": MLXArray.ones([config.hiddenSize, config.hiddenSize]),
            "language_model.mtp.fc_hidden.weight": MLXArray.ones([config.hiddenSize, config.hiddenSize]),
            "language_model.mtp.pre_fc_norm_embedding.weight": MLXArray.zeros([config.hiddenSize]),
            "language_model.mtp.pre_fc_norm_hidden.weight": MLXArray.zeros([hcHidden]),
        ]
        let gateUp = MLXArray.ones([config.numExperts, config.moeIntermediateSize * 2, config.hiddenSize])
        let down = MLXArray.ones([config.numExperts, config.hiddenSize, config.moeIntermediateSize])
        weights["language_model.mtp.layers.0.mlp.experts.gate_up_proj.weight"] = gateUp
        weights["language_model.mtp.layers.0.mlp.experts.down_proj.weight"] = down

        let remapped = Qwen4ExpModel.remapWeights(weights, layerCount: config.hiddenLayers)
        #expect(remapped["language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight"] != nil)
        #expect(remapped["language_model.mtp.layers.0.mlp.experts.gate_up_proj.weight"] == nil)

        model.attachNativeMtp(from: remapped)
        #expect(model.nativeMtpAvailable)
        #expect(model.mtpBlockSize == 2)

        let tokens = MLXArray(Array(Int32(1) ..< Int32(3))).reshaped([1, 2])
        let embed = model.mtpEmbed(tokens)
        #expect(embed.shape == [1, 2, config.hiddenSize])
        let hidden = MLXArray.ones([1, 2, hcHidden])
        let draftCache = model.mtpNewCache(parameters: nil)
        #expect(draftCache.count == 1)
        let out = model.mtpForward(tokenEmbed: embed, hidden: hidden, cache: draftCache)
        eval(out)
        #expect(out.shape == [1, 2, hcHidden])
        let logits = model.mtpLmHead(out)
        eval(logits)
        #expect(logits.shape == [1, 2, config.vocabularySize])
    }

    @Test("qwen4_moe mlx-lm layout: per-head n-gram tables, folded norms, fused inject")
    func qwen4MoeMlxLmLayout() throws {
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: tinyTextJSON)
        let model = Qwen4ExpModel(config)
        let hc = config.hcCount, lowrank = config.hcLowrank, hcHidden = config.hiddenSize * hc
        let p = "model.layers.0"
        let weights: [String: MLXArray] = [
            "\(p).ple.ple_embedding.ngram_embedding.0.weight": MLXArray.ones([11, 32]),
            "\(p).attn_hyper_connection.hc_norm.weight": MLXArray.ones([hcHidden]),
            "\(p).attn_hyper_connection.input_mix_weight_down.weight":
                MLXArray.ones([lowrank + hc, hcHidden]),
            "\(p).linear_attn.norm.weight": MLXArray.ones([8]),
        ]
        let out = model.sanitize(weights: weights)
        let lm = "language_model.model.layers.0"
        #expect(out["\(lm).ple.ple_embedding.ngram_embedding.shards.0.weight"]?.shape == [11, 32])
        // Block inject stays fused in the down projection (one matmul at decode).
        #expect(out["\(lm).attn_hyper_connection.input_mix_weight_down.weight"]?.shape == [lowrank + hc, hcHidden])
        #expect(out["\(lm).attn_hyper_connection.block_inject_weight.weight"] == nil)
        #expect(out["\(lm).attn_hyper_connection.hc_norm.weight"]?.sum().item(Float.self) == 0)
        #expect(out["\(lm).linear_attn.norm.weight"]?.sum().item(Float.self) == 8)

        // The model switched to one table per head and still runs a forward pass.
        let params = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        #expect(params["\(lm).ple.ple_embedding.ngram_embedding.shards.0.weight"]?.shape == [11, 32])
        #expect(params["\(lm).ple.ple_embedding.ngram_embedding.shards.1.weight"] == nil)
        let tokens = MLXArray([Int32(3), 5, 7]).reshaped([1, 3])
        let logits = model(tokens, cache: try model.newCache(parameters: nil))
        eval(logits)
        #expect(logits.shape == [1, 3, config.vocabularySize])
    }

    /// bf16 checkpoints must stay bf16 after sanitize: a float32 n-gram scale or
    /// folded norm promotes the whole residual stream (2.5x slower decode).
    @Test("mlx-lm sanitize keeps the checkpoint float dtype")
    func mlxLmLayoutKeepsDtype() throws {
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: tinyTextJSON)
        let model = Qwen4ExpModel(config)
        let hcHidden = config.hiddenSize * config.hcCount
        let p = "model.layers.0"
        let out = model.sanitize(weights: [
            "\(p).ple.ple_embedding.ngram_embedding.0.weight": MLXArray.ones([11, 32], dtype: .bfloat16),
            "\(p).attn_hyper_connection.hc_norm.weight": MLXArray.ones([hcHidden], dtype: .bfloat16),
        ])
        let lm = "language_model.model.layers.0"
        #expect(out["\(lm).attn_hyper_connection.hc_norm.weight"]?.dtype == .bfloat16)
        let scales = out.filter { $0.key.hasSuffix("weightScale") }
        #expect(!scales.isEmpty)
        #expect(scales.values.allSatisfy { $0.dtype == .bfloat16 })
    }

    @Test("qwen4_moe types are registered and routed to qwen")
    func qwen4MoeRegistered() async throws {
        var json = try JSONSerialization.jsonObject(with: tinyTextJSON) as! [String: Any]
        json["model_type"] = "qwen4_moe_text"
        let data = try JSONSerialization.data(withJSONObject: ["model_type": "qwen4_moe", "text_config": json])
        let model = try await LLMTypeRegistry.shared.createModel(configuration: data, modelType: "qwen4_moe")
        #expect(model is Qwen4ExpModel)
    }

    /// Decode (L == 1) runs the hyper-connection gates, mix and inject as compiled
    /// kernels. They must give the same logits as the eager ops.
    @Test("compiled decode hyper connection matches eager ops", .serialized)
    func compiledHyperConnectionMatchesEager() throws {
        let config = try JSONDecoder().decode(Qwen4ExpTextConfiguration.self, from: tinyTextJSON)
        let model = Qwen4ExpModel(config)
        let p = "model.layers.0"
        let hcHidden = config.hiddenSize * config.hcCount
        // mlx-lm layout switches every layer to the fused inject down projection.
        _ = model.sanitize(weights: [
            "\(p).attn_hyper_connection.input_mix_weight_down.weight":
                MLXArray.ones([config.hcLowrank + config.hcCount, hcHidden]),
        ])
        MLXRandom.seed(7)
        // Random bf16 weights; integer buffers (n-gram constants) stay as they are.
        let params = model.parameters().flattened().map { key, value in
            value.dtype.isFloatingPoint
                ? (key, MLXRandom.normal(value.shape).asType(.bfloat16) * 0.2) : (key, value)
        }
        model.update(parameters: ModuleParameters.unflattened(params))
        eval(model)

        func decodeLogits() throws -> MLXArray {
            let cache = try model.newCache(parameters: nil)
            eval(model(MLXArray([Int32(3), 5, 7]).reshaped([1, 3]), cache: cache))
            var last = MLXArray(0)
            for t in [Int32(9), 11, 2] {
                last = model(MLXArray([t]).reshaped([1, 1]), cache: cache)
                eval(last)
            }
            return last.asType(.float32)
        }
        Qwen4ExpFused.isEnabled = false
        defer { Qwen4ExpFused.isEnabled = true }
        let eager = try decodeLogits()
        Qwen4ExpFused.isEnabled = true
        let compiled = try decodeLogits()
        #expect(compiled.shape == eager.shape)
        let diff = abs(compiled - eager).max().item(Float.self)
        let scale = abs(eager).max().item(Float.self)
        #expect(diff <= 0.02 * max(scale, 1), "max diff \(diff) vs scale \(scale)")
    }
}
