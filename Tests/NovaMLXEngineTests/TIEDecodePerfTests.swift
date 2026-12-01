import Foundation
import Testing
import MLX
import MLXLMCommon

@testable import NovaMLXCore
@testable import NovaMLXEngine

/// In-process decode benchmark for a TIE (expert-streamed) model directory.
///
///     NOVA_TIE_MODEL=<dir with tier-manifest.json> NOVA_TIE_TOKENS=64 \
///     NOVA_TIE_TIER1_MB=16000 ./build.sh test --filter TIEDecodePerfTests
///
/// Prints per-token wall time and the prefill time, so changes to the
/// per-expert hot path (TierHookInstallator.applyPerExpertStreaming) can be
/// measured without the server in the loop. Skipped when the variable is unset.
@Suite("TIE decode perf", .serialized)
struct TIEDecodePerfTests {
    @Test("Per-expert streaming decode speed")
    func decodeSpeed() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_TIE_MODEL"] else { return }
        let tokens = ProcessInfo.processInfo.environment["NOVA_TIE_TOKENS"].flatMap(Int.init) ?? 64
        let tier1MB = ProcessInfo.processInfo.environment["NOVA_TIE_TIER1_MB"].flatMap(Int.init)
        await CustomModelRegistration.ensureRegistered()

        let engine = MLXEngine()
        let url = URL(fileURLWithPath: path)
        // NOVA_TIE_NOPOLICY=1: no hooks, so the plain compiled decode runs over
        // whatever the directory loads (expert shards stay unloaded). Same
        // kernels, same shapes: a per-token GPU baseline for the machine's
        // current load, not a correctness run.
        let noPolicy = ProcessInfo.processInfo.environment["NOVA_TIE_NOPOLICY"] == "1"
        let policy = noPolicy ? nil : await TieredOffloadPolicy.bindIfTiered(modelDir: url, metrics: engine.metricsStore)
        if let tier1MB, let policy {
            policy.weightManager.tier1BudgetBytes = Int64(tier1MB) * 1_048_576
        }
        let config = ModelConfig(identifier: ModelIdentifier(id: "tie-perf-probe", family: .other))
        let tLoad = Date()
        _ = try await engine.loadModel(from: url, config: config, skipMemoryGate: true)
        let loaded = engine.getContainer(for: "tie-perf-probe")
        if let container = loaded {
            container.tierPolicy = policy
            await container.applyTierPolicyToModel()
        }
        guard let container = loaded?.mlxContainer else {
            Issue.record("no container")
            return
        }
        let tokenizer = await container.tokenizer
        print(String(format: "TIE-PERF load %.1f s, MLX active %.1f GB, tier1 budget %.1f GB",
                     Date().timeIntervalSince(tLoad),
                     Double(MLX.Memory.activeMemory) / 1e9,
                     Double(policy?.weightManager.tier1BudgetBytes ?? 0) / 1e9))

        // NOVA_TIE_LAYER_PROBE=1: run each decoder layer both ways on the same
        // input -- the hooked eager call vs the piece body (explicit KDA states)
        // -- and report the first layer whose outputs differ.
        if ProcessInfo.processInfo.environment["NOVA_TIE_LAYER_PROBE"] == "1" {
            try await container.perform { context, _ in
                guard let model = context as? BailingMoeV3Model else { return }
                let inner = model.model
                let prompt = MLXArray([Int32(11), Int32(22), Int32(33)]).reshaped([1, 3])
                let cacheE = try! model.newCache(parameters: nil)
                let cacheP = try! model.newCache(parameters: nil)
                // Warm both caches with the same prefill through the eager path.
                _ = inner(prompt, cache: cacheE)
                _ = inner(prompt, cache: cacheP)
                MLX.eval(cacheE.flatMap { $0.state }, cacheP.flatMap { $0.state })
                var hE = MLXRandom.normal([1, 1, 2560]).asType(.bfloat16)
                var hP = hE
                MLX.eval(hE)
                for i in 0..<inner.layers.count {
                    let layer = inner.layers[i]
                    hE = layer(hE, cache: cacheE[i])
                    if layer.isLinear {
                        let mc = cacheP[i] as! MambaCache
                        let (h2, c2, r2) = layer.linearLayerBody(x: hP, convState: mc[0]!, recState: mc[1]!)
                        hP = h2
                        mc[0] = c2; mc[1] = r2; mc.advance(1)
                    } else {
                        let (q, qPe, kPe, kv, g) = layer.attentionPreBody(hP)
                        let attn = inner.attentionCacheStepForProbe(layer: i, queries: q, qPe: qPe, kPe: kPe, kvLatent: kv, cache: cacheP[i])
                        hP = layer.attentionPostBody(x: hP, attn: attn, gate: g)
                    }
                    let d = (hE.asType(.float32) - hP.asType(.float32)).abs().max()
                    MLX.eval(hE, hP, d)
                    let dv = d.item(Float.self)
                    if dv > 0.02 || i < 3 {
                        print(String(format: "TIE-LAYER %2d %@ resident=%d: max |diff| %.4f (scale %.2f)", i, layer.isLinear ? "KDA" : "MLA", layer.hasMoE ? 1 : 0, dv, hE.abs().max().item(Float.self)))
                    }
                    if dv > 1 { print("TIE-LAYER diverged at \(i)"); break }
                }
            }
            return
        }
        // NOVA_TIE_MICRO=1: one-layer micro-benchmarks behind the tiered decode.
        // What they showed (M4 Max, 2026-12): the expert stack is ~0.03 ms, one
        // gather over a stacked [8, ...] table ~0.2 ms, a pure readback ~0.12 ms,
        // a compiled MoE+KDA piece ~0.7 ms in a tight loop -- and 3-5x that when
        // the GPU idles 1-2 ms before it, which is what a per-layer readback does.
        if ProcessInfo.processInfo.environment["NOVA_TIE_MICRO"] == "1" {
            try await container.perform { context, _ in
                guard let model = context as? BailingMoeV3Model else { return }
                let layer = model.model.layers[3]
                guard let projections = layer.tierProjections else {
                    Issue.record("no tier projections"); return
                }
                let gl = layer.mlp as! BailingV3MoE
                let raw: [Int32] = [3, 9, 77, 200, 201, 300, 400, 511]
                let experts = try! TierExpertResolver.resolve(projections, rawIndices: raw.map(Int.init), indicesShape: [1, 8])
                let a = experts.arrays
                let x = MLXRandom.normal([1, 1, 1, 2560]).asType(.bfloat16)
                let idx = MLXArray(raw).reshaped([1, 8])
                let w8 = MLXArray.ones([1, 8]).asType(.bfloat16)
                let h = MLXRandom.normal([1, 1, 2560]).asType(.bfloat16)
                let kda = layer.attention as! BailingV3KDA
                var mamba = MambaCache()
                _ = kda(layer.inputLayerNorm(MLXRandom.normal([1, 2, 2560]).asType(.bfloat16)), cache: mamba)
                let conv = mamba[0]!
                let rec = mamba[1]!
                MLX.eval(a, x, idx, w8, h, conv, rec)

                func time(_ label: String, _ n: Int = 20, _ body: () -> MLXArray) {
                    var samples: [Double] = []
                    var last: MLXArray?
                    for _ in 0..<(n + 3) {
                        let t0 = DispatchTime.now()
                        last = body()
                        MLX.eval(last!)
                        samples.append(Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6)
                    }
                    samples.removeFirst(3)
                    let sorted = samples.sorted()
                    print(String(format: "TIE-MICRO %@: median %.3f ms, min %.3f ms", label, sorted[n / 2], sorted[0]))
                    withExtendedLifetime(last) {}
                }

                // Equivalence: the hooked SwitchGLU path (hook resolves and stacks
                // the experts itself) vs applyWithWeights with the same routing.
                do {
                    let routed = gl(h)
                    let (ri, rw) = gl.route(h)
                    MLX.eval(ri)
                    let rexperts = try! TierExpertResolver.resolve(
                        projections, rawIndices: ri.asArray(Int32.self).map(Int.init), indicesShape: ri.shape)
                    let direct = gl.apply(h, indices: ri, weights: rw, experts: rexperts)
                    let diff = (routed.asType(.float32) - direct.asType(.float32)).abs().max()
                    MLX.eval(routed, direct, diff)
                    print("TIE-MICRO hooked path vs applyWithWeights: max |diff| = \(diff.item(Float.self))")
                }

                // Global-index gather on the full [512, ...] table vs local-index
                // gather on the stacked subset: same experts, same routes.
                do {
                    let wm = projections.gate.policy.weightManager
                    let table = try! wm.readLayerStacked(layer: 3)
                    let gp = gl.switchMLP.gateProj as! QuantizedSwitchLinear
                    let key = "model.layers.3.switch_mlp.gate_proj"
                    let w = table[key + ".weight"]!, sc = table[key + ".scales"]!, bi = table[key + ".biases"]!
                    MLX.eval(w, sc, bi)
                    let global = MLX.gatherQuantizedMM(x, w, scales: sc, biases: bi, rhsIndices: idx, transpose: true, groupSize: gp.groupSize, bits: gp.bits, mode: gp.mode, sortedIndices: false)
                    let local = bailingV3TierGather(x, gl.switchMLP.gateProj, a[0], a[1], a[2], a[9])
                    let d = (global.asType(.float32) - local.asType(.float32)).abs().max()
                    MLX.eval(global, local, d)
                    print("TIE-MICRO full-table global gather vs stacked local gather: max |diff| = \(d.item(Float.self)), scale \(global.abs().max().item(Float.self))")
                }
                time("stack 8 experts x3") { MLX.stacked([a[0]][0...], axis: 0) }
                time("gatherQMM stacked (held)") {
                    bailingV3TierGather(x, gl.switchMLP.gateProj, a[0], a[1], a[2], a[9])
                }
                time("pure readback asArray") { idx + 0 }
                time("tierMoe (eager)") { layer.tierMoe(residual: h, normed: h, indices: idx, weights: w8, experts: a) }
                time("piece eager (moe+KDA pre)") {
                    let h2 = layer.tierMoe(residual: h, normed: h, indices: idx, weights: w8, experts: a)
                    return layer.tierLinearPreMoe(x: h2, convState: conv, recState: rec).0
                }
                nonisolated(unsafe) var layerRef = layer
                let compiledPiece = MLX.compile { (args: [MLXArray]) -> [MLXArray] in
                    let h2 = layerRef.tierMoe(
                        residual: args[0], normed: args[1], indices: args[2], weights: args[3],
                        experts: Array(args[4..<14]))
                    let r = layerRef.tierLinearPreMoe(x: h2, convState: args[14], recState: args[15])
                    return [r.0, r.1, r.4, r.5, r.2, r.3]
                }
                time("piece compiled (moe+KDA pre)") { compiledPiece([h, h, idx, w8] + a + [conv, rec])[0] }
                // The DVFS knee: the same piece after an idle gap of the given
                // length (what a route readback leaves per layer).
                for gapUs in [400, 1000, 2000] {
                    time("piece compiled, \(Double(gapUs) / 1000) ms idle before each") {
                        _ = idx.asArray(Int32.self)
                        usleep(UInt32(gapUs))
                        return compiledPiece([h, h, idx, w8] + a + [conv, rec])[0]
                    }
                }
            }
            return
        }
        if ProcessInfo.processInfo.environment["NOVA_TIE_PARITY"] == "1" {
            let ids = try tokenizer.applyChatTemplate(
                messages: [["role": "user", "content": "Explain in detail how a lighthouse lens works."]],
                tools: nil, additionalContext: ["enable_thinking": false])
            try await container.perform { context, _ in
                guard let model = context as? BailingMoeV3Model else { return }
                var parameters = GenerateParameters()
                parameters.temperature = 0
                func run(tiered: Bool) -> [Int] {
                    BailingMoeV3Inner.tieredDecodeOverride = true
                    BailingMoeV3Inner.eagerPiecesOverride = !tiered
                    defer {
                        BailingMoeV3Inner.tieredDecodeOverride = nil
                        BailingMoeV3Inner.eagerPiecesOverride = nil
                    }
                    var it = try! TokenIterator(
                        input: LMInput(text: .init(tokens: MLXArray(ids))),
                        model: model, cache: try! model.newCache(parameters: parameters),
                        processor: nil, sampler: parameters.sampler(), maxTokens: tokens)
                    var out: [Int] = []
                    while let t = it.next() { out.append(t) }
                    return out
                }
                // Compiled pieces vs the same pieces uncompiled: both go through
                // `attentionCacheStep`, so they must agree token for token. (The
                // eager hooked path uses a different MLA form for decode and is
                // known to flip near-tie argmaxes against any compiled decode.)
                _ = run(tiered: true)
                let eagerPieces = run(tiered: false)
                let compiled = run(tiered: true)
                let firstDiff = (0..<min(eagerPieces.count, compiled.count)).first { eagerPieces[$0] != compiled[$0] }
                print("TIE-PARITY eager pieces(\(eagerPieces.count)) vs compiled pieces(\(compiled.count)): \(firstDiff.map { "first difference at token \($0)" } ?? "identical")")
                print("TIE-PARITY text: \(tokenizer.decode(tokenIds: compiled).prefix(160))")
                if firstDiff != nil { Issue.record("compiled tiered decode diverged from its uncompiled pieces at token \(firstDiff!)") }
            }
            return
        }
        // NOVA_TIE_PROMPT=<file> replaces the prompt (routing predictability is
        // text-dependent, so the window analysis samples more than one text).
        let prompt = ProcessInfo.processInfo.environment["NOVA_TIE_PROMPT"]
            .flatMap { try? String(contentsOfFile: $0, encoding: .utf8) }
            ?? "Write a detailed essay about why lighthouses were built where they were, covering trade routes, weather, and the lives of their keepers."
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": prompt]],
            tools: nil, additionalContext: ["enable_thinking": false])
        try await container.perform { context in
            guard let model = context.model as? LanguageModel else {
                Issue.record("not a LanguageModel")
                return
            }
            var parameters = GenerateParameters()
            parameters.temperature = 0
            var it = try TokenIterator(
                input: LMInput(text: .init(tokens: MLXArray(ids))),
                model: model, cache: try model.newCache(parameters: parameters),
                processor: nil, sampler: parameters.sampler(), maxTokens: tokens)
            let t0 = Date()
            var first: Double = 0
            var times: [Double] = []
            var prev = Date()
            var n = 0
            var generated: [Int] = []
            while let token = it.next() {
                generated.append(token)
                let now = Date()
                if n == 0 {
                    first = now.timeIntervalSince(t0)
                } else {
                    times.append(now.timeIntervalSince(prev))
                }
                prev = now
                n += 1
            }
            let warm = times.dropFirst(4)
            let mean = warm.isEmpty ? 0 : warm.reduce(0, +) / Double(warm.count)
            print(String(format: "TIE-PERF prompt %d tok: TTFT %.2f s; decode %d tok: first %.1f ms, steady mean %.1f ms (%.1f tok/s), max %.1f ms; MLX active %.1f GB, cache/limit %.1f/%.1f GB",
                         ids.count, first, n, times.first.map { $0 * 1000 } ?? 0,
                         mean * 1000, mean > 0 ? 1 / mean : 0, (times.max() ?? 0) * 1000,
                         Double(MLX.Memory.activeMemory) / 1e9,
                         Double(MLX.Memory.cacheMemory) / 1e9, Double(MLX.Memory.memoryLimit) / 1e9))
            print("TIE-PERF text: \(tokenizer.decode(tokenIds: generated).prefix(200).replacingOccurrences(of: "\n", with: " "))")
            let (t0b, _, t2) = policy?.weightManager.tierSizes() ?? (0, 0, 0)
            print(String(format: "TIE-PERF expert cache hits %d misses %d (%.0f%% hit)",
                         policy?.weightManager.expertCacheHits ?? 0, policy?.weightManager.expertCacheMisses ?? 0,
                         100 * Double(policy?.weightManager.expertCacheHits ?? 0)
                             / Double(max(1, (policy?.weightManager.expertCacheHits ?? 0) + (policy?.weightManager.expertCacheMisses ?? 0)))))
            print(String(format: "TIE-PERF ssdOps %d ssdGB %.2f tier0 %.1f GB tier2 %.1f GB loadedBytes %.1f GB",
                         policy?.weightManager.ssdReadOps ?? 0,
                         Double(policy?.weightManager.ssdBytesRead ?? 0) / 1e9,
                         Double(t0b) / 1e9, Double(t2) / 1e9,
                         Double(TierContextStore.shared.loadedBytes) / 1e9))
        }
    }
}
