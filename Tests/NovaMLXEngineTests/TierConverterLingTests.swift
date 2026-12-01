import Foundation
import MLX
import XCTest
@testable import NovaMLXEngine

/// ExpertShardConverter on a Ling-3.2-shaped checkpoint: stacked 4-bit experts
/// with no `quantization` config block, mixed bf16/quantized projections, and a
/// NextN (MTP) layer appended after the trunk.
final class TierConverterLingTests: XCTestCase {
    private var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent("tie-ling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmp)
    }

    func testStackedQuantizationInference() {
        // weight [E, out, in*bits/32], scales [E, out, in/group], in = 2560.
        // Ling-3.2-air gate_proj: in = 2560 -> packed 320, scales 40: 4-bit, group 64.
        XCTAssertEqual(
            ExpertShardConverter.stackedQuantization(
                weight: MLXArray.zeros([4, 768, 320]), scales: MLXArray.zeros([4, 768, 40]), inputDim: 2560),
            .init(bits: 4, groupSize: 64))
        // Same packed/scales ratio, 8-bit gs32 over in = 1280.
        XCTAssertEqual(
            ExpertShardConverter.stackedQuantization(
                weight: MLXArray.zeros([4, 768, 320]), scales: MLXArray.zeros([4, 768, 40]), inputDim: 1280),
            .init(bits: 8, groupSize: 32))
        XCTAssertNil(
            ExpertShardConverter.stackedQuantization(
                weight: MLXArray.zeros([4, 512, 128]), scales: MLXArray.zeros([4, 512, 17]), inputDim: 512))
    }

    func testConvertsLingShapeWithNextNLayer() throws {
        let cfg: [String: Any] = [
            "model_type": "bailing_hybrid", "hidden_size": 64, "num_hidden_layers": 1,
            "num_experts": 4, "num_nextn_predict_layers": 1, "vocab_size": 32,
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: tmp.appendingPathComponent("config.json"))
        var w: [String: MLXArray] = [:]
        w["model.word_embeddings.weight"] = MLXArray.zeros([32, 64])
        w["lm_head.weight"] = MLXArray.zeros([32, 64])
        w["model.norm.weight"] = MLXArray.ones([64])
        // Layer 0: quantized q_proj (4-bit gs64 over in=64: packed 8, scales 1), bf16 b_proj.
        w["model.layers.0.attention.q_proj.weight"] = MLXArray.zeros([64, 8], dtype: .uint32)
        w["model.layers.0.attention.q_proj.scales"] = MLXArray.ones([64, 1])
        w["model.layers.0.attention.q_proj.biases"] = MLXArray.zeros([64, 1])
        w["model.layers.0.attention.b_proj.weight"] = MLXArray.zeros([4, 64])
        w["model.layers.0.input_layernorm.weight"] = MLXArray.ones([64])
        w["model.layers.0.mlp.gate.weight"] = MLXArray.zeros([4, 64])
        // Stacked experts: [E, out, in*4/32] and [E, out, in/64] with in = 64.
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            w["model.layers.0.mlp.switch_mlp.\(proj).weight"] = MLXArray.zeros([4, 32, 8], dtype: .uint32)
            w["model.layers.0.mlp.switch_mlp.\(proj).scales"] = MLXArray.ones([4, 32, 1])
            w["model.layers.0.mlp.switch_mlp.\(proj).biases"] = MLXArray.zeros([4, 32, 1])
        }
        // NextN layer (index == num_hidden_layers): bf16 everywhere.
        w["model.layers.1.eh_proj.weight"] = MLXArray.zeros([64, 128])
        w["model.layers.1.enorm.weight"] = MLXArray.ones([64])
        w["model.layers.1.hnorm.weight"] = MLXArray.ones([64])
        w["model.layers.1.final_layernorm.weight"] = MLXArray.ones([64])
        w["model.layers.1.attention.q_proj.weight"] = MLXArray.zeros([64, 64])
        w["model.layers.1.attention.b_proj.weight"] = MLXArray.zeros([4, 64])
        try MLX.save(arrays: w, url: tmp.appendingPathComponent("model.safetensors"))

        try ExpertShardConverter.convert(at: tmp)

        let manifest = try TierManifestLoader.loadIfPresent(modelDir: tmp)
        let m = try XCTUnwrap(manifest)
        XCTAssertEqual(m.strategy, .mixed)
        XCTAssertEqual(m.layout, "stacked")
        XCTAssertEqual(m.quantization, .init(bits: 4, groupSize: 64))
        XCTAssertEqual(m.expertCount, 4)
        XCTAssertEqual(Set(m.experts.map(\.layer)), [0])
        XCTAssertTrue(m.experts.allSatisfy { $0.tensors.contains("model.layers.0.switch_mlp.gate_proj.scales") })
        let layers = try XCTUnwrap(m.layers)
        XCTAssertEqual(Set(layers.map(\.layer)), [0, 1])
        let layer0 = layers.first { $0.layer == 0 }
        XCTAssertTrue(layer0?.tensors.contains("model.layers.0.attention.q_proj.scales") ?? false)
        XCTAssertTrue(layer0?.tensors.contains("model.layers.0.attention.b_proj.weight") ?? false)
        // The NextN layer's shard uses the Swift model's mtp.* names.
        let layer1 = try XCTUnwrap(layers.first { $0.layer == 1 })
        XCTAssertTrue(layer1.tensors.contains("mtp.layer.attention.q_proj.weight"))
        XCTAssertTrue(layer1.tensors.contains("mtp.eh_proj.weight"))

        // tier0 keeps embeddings, lm_head, norms and the router.
        let tier0 = try MLX.loadArrays(url: tmp.appendingPathComponent(ExpertShardConverter.tier0Name))
        XCTAssertNotNil(tier0["model.word_embeddings.weight"])
        XCTAssertNotNil(tier0["model.layers.0.mlp.gate.weight"])
        XCTAssertNotNil(tier0["model.layers.0.input_layernorm.weight"])
        // Norms stay in tier 0, under the head's mtp.* names.
        XCTAssertNotNil(tier0["mtp.final_layernorm.weight"])
        XCTAssertNotNil(tier0["mtp.enorm.weight"])
        XCTAssertNil(tier0["model.layers.0.attention.q_proj.weight"])

        // Expert shards: one file per expert with the three projections.
        let e = try XCTUnwrap(m.experts.first { $0.expert == 2 })
        let expert = try MLX.loadArrays(url: tmp.appendingPathComponent(ExpertShardConverter.shardsDirName).appendingPathComponent(e.file))
        XCTAssertEqual(expert["model.layers.0.switch_mlp.gate_proj.weight"]?.shape, [32, 8])
        XCTAssertEqual(expert["model.layers.0.switch_mlp.down_proj.scales"]?.shape, [32, 1])

        // Removing the layout restores the source shards.
        try ExpertShardConverter.removeLayout(at: tmp)
        XCTAssertFalse(TierManifestLoader.isTiered(tmp))
        XCTAssertTrue(FileManager.default.fileExists(atPath: tmp.appendingPathComponent("model.safetensors").path))
    }
}
