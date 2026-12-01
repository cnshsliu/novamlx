import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import XCTest
@testable import NovaMLXEngine

/// Manual: `NOVA_LING3_TIE_DIR=<tiered pack> swift test -c release --filter TierLingDiagnostic`.
/// Loads the TIE layout in-process, runs one forward, and checks that every hooked
/// module ended up holding the shard tensors it should.
final class TierLingDiagnosticTests: XCTestCase {
    func testHookedModulesMatchShards() async throws {
        guard let dir = ProcessInfo.processInfo.environment["NOVA_LING3_TIE_DIR"] else { return }
        let url = URL(fileURLWithPath: dir)
        await CustomModelRegistration.ensureRegistered()
        let manifest = try XCTUnwrap(TierManifestLoader.loadIfPresent(modelDir: url))
        let policy = TieredOffloadPolicy(manifest: manifest, modelDir: url, metrics: nil)
        try await policy.weightManager.bind(modelDir: url, manifest: manifest)
        TierHookInstallator.installIfNeeded()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: url, using: MLXEngine.tokenizerLoader)
        let modelBox = await container.perform { context in SendableBox(context.model) }
        _ = await TierHookCoordinator.shared.register(model: modelBox.value, policy: policy, strategy: manifest.strategy)
        try await container.perform { context in
            let model = context.model as! BailingMoeV3Model
            let tokens = MLXArray([1, 2, 3, 4, 5]).reshaped(1, 5)
            let cache = try model.newCache(parameters: nil)
            let logits = model(tokens, cache: cache)
            eval(logits)
            print("TIE-DIAG logits[0,0,:5] = \(logits[0..., 0, 0..<5].asArray(Float.self))  argmax last = \(argMax(logits[0..., -1, 0...], axis: -1).item(Int32.self))")

            let attn0 = model.model.layers[2].attention as! BailingV3KDA
            let ctx = TierContextStore.shared.get(ObjectIdentifier(attn0.qProj), kind: .linear)
            print("TIE-DIAG ctx for L2 q_proj: path=\(ctx?.path ?? "nil") layer=\(ctx?.layerIdx ?? -1) kind=\(String(describing: ctx?.shardKind)); loadedBytes=\(TierContextStore.shared.loadedBytes); hooks: lin=\(TierHooks.linearSyncHook != nil) sw=\(TierHooks.switchLinearSyncHook != nil); qProj type=\(type(of: attn0.qProj))")
            // Layer 2 (KDA + MoE): compare every module against the shard tensors.
            let shard = try policy.weightManager.readLayer(layer: 2)
            let layer = model.model.layers[2]
            func check(_ label: String, _ module: Module, _ path: String) {
                let name = "model.layers.2." + path
                if let q = module as? QuantizedLinear {
                    let w = q.weight
                    let s: MLXArray? = q.scales
                    let b: MLXArray? = q.biases
                    let sameW = shard[name + ".weight"].map { MLX.arrayEqual($0.asType(.int32), w.asType(.int32)).item(Bool.self) } ?? false
                    print("TIE-DIAG \(label) QuantizedLinear w=\(w.shape) \(w.dtype) scales=\(s?.shape ?? []) biases=\(b?.shape ?? []) shardW=\(shard[name + ".weight"]?.shape ?? []) sameW=\(sameW) groupSize=\(q.groupSize) bits=\(q.bits)")
                } else if let l = module as? Linear {
                    let same = shard[name + ".weight"].map { MLX.arrayEqual($0.asType(.float32), l.weight.asType(.float32)).item(Bool.self) } ?? false
                    print("TIE-DIAG \(label) Linear w=\(l.weight.shape) \(l.weight.dtype) shardW=\(shard[name + ".weight"]?.shape ?? []) same=\(same) sum=\(l.weight.asType(.float32).sum().item(Float.self))")
                } else {
                    let p = module.parameters().flattened()
                    for (k, v) in p.prefix(3) {
                        let same = shard[k].map { MLX.arrayEqual($0.asType(.float32), v.asType(.float32)).item(Bool.self) } ?? false
                        print("TIE-DIAG \(label) \(k) \(v.shape) shard=\(shard[k]?.shape ?? []) same=\(same)")
                    }
                }
            }
            let attn = layer.attention as! BailingV3KDA
            check("L2 q_proj", attn.qProj, "attention.q_proj")
            check("L2 b_proj", attn.bProj, "attention.b_proj")
            check("L2 f_proj", attn.fProj, "attention.f_proj")
            check("L2 shared gate", (layer.mlp as! BailingV3MoE).sharedExperts.gateProj, "mlp.shared_experts.gate_proj")
            let router = (layer.mlp as! BailingV3MoE).gate
            let tier0 = try MLX.loadArrays(url: url.appendingPathComponent(manifest.tier0File))
            let routerSame = tier0["model.layers.2.mlp.gate.weight"].map { MLX.arrayEqual($0.asType(.float32), router.weight.asType(.float32)).item(Bool.self) } ?? false
            print("TIE-DIAG L2 router w=\(router.weight.shape) \(type(of: router)) same=\(routerSame)")
            let aLog = attn.aLog, dtb = attn.dtBias
            print("TIE-DIAG L2 A_log \(aLog.shape) shard=\(shard["model.layers.2.attention.A_log"]?.shape ?? []) same=\(shard["model.layers.2.attention.A_log"].map { MLX.arrayEqual($0.asType(.float32), aLog.asType(.float32)).item(Bool.self) } ?? false)")
            print("TIE-DIAG L2 dt_bias same=\(shard["model.layers.2.attention.dt_bias"].map { MLX.arrayEqual($0.asType(.float32), dtb.asType(.float32)).item(Bool.self) } ?? false)")
            let conv = attn.qConv.weight
            print("TIE-DIAG L2 q_conv1d \(conv.shape) shard=\(shard["model.layers.2.attention.q_conv1d.weight"]?.shape ?? []) same=\(shard["model.layers.2.attention.q_conv1d.weight"].map { MLX.arrayEqual($0.asType(.float32), conv.asType(.float32)).item(Bool.self) } ?? false)")
            let sw = (layer.mlp as! BailingV3MoE).switchMLP.gateProj
            print("TIE-DIAG L2 switch gate_proj stacked w=\(sw.weight.shape) scales=\((sw as? QuantizedSwitchLinear)?.scales.shape ?? []) tieLocalIndices=\(sw.tieLocalIndices?.shape ?? [])")
            // MLA layer 5: embed_q / unembed_out
            let shard5 = try policy.weightManager.readLayer(layer: 5)
            let mla = model.model.layers[5].attention as! BailingV3MLA
            let eq = shard5["model.layers.5.attention.embed_q.weight"].map { MLX.arrayEqual($0.asType(.float32), mla.embedQ.weight.asType(.float32)).item(Bool.self) } ?? false
            print("TIE-DIAG L5 embed_q same=\(eq) kv_a same=\(shard5["model.layers.5.attention.kv_a_proj_with_mqa.weight"].map { MLX.arrayEqual($0.asType(.float32), mla.kvAProj.weight.asType(.float32)).item(Bool.self) } ?? false)")
            print("TIE-DIAG lm_head \(type(of: model.lmHead)) w=\(model.lmHead?.weight.shape ?? []) embed \(type(of: model.model.wordEmbeddings)) \(model.model.wordEmbeddings.weight.dtype)")
        }
    }
}
