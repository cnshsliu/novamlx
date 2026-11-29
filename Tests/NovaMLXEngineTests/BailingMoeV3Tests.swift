import Foundation
import Testing
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
@testable import NovaMLXEngine

/// Ling 3.x parity against mlx-lm `bailing_moe_v3` (+ SwiGLU clamp).
/// Fixture: `python make_ref.py $BAILING_V3_FIXTURE` (see Scripts/bailing-v3-ref.py).
@Suite("Bailing MoE V3 (Ling 3.x)", .serialized)
struct BailingMoeV3Tests {
    @Test("V3 detection keeps Ling 2.x on BailingHybrid")
    func detectsV3() {
        let v3 = #"{"model_type":"bailing_hybrid","architectures":["BailingMoeV3ForCausalLM"]}"#
        let v2 = #"{"model_type":"bailing_hybrid","architectures":["BailingMoeV2_5ForCausalLM"]}"#
        #expect(BailingMoeV3Configuration.isV3Config(Data(v3.utf8)))
        #expect(!BailingMoeV3Configuration.isV3Config(Data(v2.utf8)))
    }

    @Test("Logits match mlx-lm reference (prefill + 3 decode steps)")
    func matchesReference() throws {
        guard let dir = ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] else { return }
        let url = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data)
        let model = BailingMoeV3Model(config)
        let raw = try MLX.loadArrays(url: url.appendingPathComponent("model.safetensors"))
        let weights = model.sanitize(weights: raw)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        let ref = try MLX.loadArrays(url: url.appendingPathComponent("ref.safetensors"))
        let tokens = ref["tokens"]!
        let expected = ref["logits"]!

        let cache = try model.newCache(parameters: nil)
        var outs = [model(tokens[0..<7].reshaped(1, 7), cache: cache)[0]]
        for i in 7..<10 {
            outs.append(model(tokens[i..<(i + 1)].reshaped(1, 1), cache: cache)[0])
        }
        let got = MLX.concatenated(outs, axis: 0)
        let diff = MLX.abs(got - expected).max().item(Float.self)
        let scale = MLX.abs(expected).max().item(Float.self)
        print("bailing v3 max |diff| = \(diff) (ref max \(scale))")
        #expect(diff < 2e-3 * max(1, scale))
        #expect(MLX.argMax(got, axis: -1).asArray(Int32.self)
            == MLX.argMax(expected, axis: -1).asArray(Int32.self))
    }
}

/// Manual real-weight smoke test:
/// `NOVA_LING3_MODEL=/Volumes/WD/nova-models/teejer/Ling-3.2-air-mlx ./build.sh test --filter BailingMoeV3RealTests`
@Suite("Ling 3.x real weights")
struct BailingMoeV3RealTests {
    @Test("greedy chat produces text")
    func greedyChat() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let t0 = Date()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        print("LING3-LOAD \(Date().timeIntervalSince(t0))s")
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "What is the capital of France? Answer in one short sentence."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let result = try await container.perform { context -> ([Int], Double, Double) in
            #expect(context.model is BailingMoeV3Model)
            let caches = try context.model.newCache(parameters: nil)
            let p0 = Date()
            var logits = context.model(MLXArray(ids.map { Int32($0) }).reshaped(1, -1), cache: caches)
            var next = argMax(logits[0, -1]).item(Int.self)
            let prefill = Date().timeIntervalSince(p0)
            var out = [next]
            let d0 = Date()
            for _ in 0..<40 {
                logits = context.model(MLXArray(Int32(next)).reshaped(1, 1), cache: caches)
                next = argMax(logits[0, -1]).item(Int.self)
                out.append(next)
                if next == 156895 || next == 156892 { break }
            }
            return (out, prefill, Double(out.count - 1) / Date().timeIntervalSince(d0))
        }
        let text = tokenizer.decode(tokenIds: result.0)
        print("LING3-PROMPT \(ids.count) tokens, prefill \(result.1)s, decode \(result.2) tok/s")
        print("LING3-OUT: \(text)")
        #expect(text.lowercased().contains("paris"))
    }

    // MARK: timing (manual; release build for meaningful numbers)

    private func ms(_ a: DispatchTime, _ b: DispatchTime) -> Double {
        Double(b.uptimeNanoseconds - a.uptimeNanoseconds) / 1e6
    }

    private func median(_ xs: [Double]) -> Double {
        let s = xs.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }

    /// One lazy step: time to build the graph on the CPU, then time to evaluate it on the GPU.
    private func timed(_ body: () -> MLXArray) -> (build: Double, gpu: Double, MLXArray) {
        let t0 = DispatchTime.now()
        let out = body()
        let t1 = DispatchTime.now()
        eval(out)
        return (ms(t0, t1), ms(t1, DispatchTime.now()), out)
    }

    private func attention(_ layer: BailingV3DecoderLayer, _ x: MLXArray, _ cache: KVCache) -> MLXArray {
        if let kda = layer.attention as? BailingV3KDA { return kda(x, cache: cache as? MambaCache) }
        return (layer.attention as! BailingV3MLA)(x, cache: cache)
    }

    private func mlp(_ layer: BailingV3DecoderLayer, _ x: MLXArray) -> MLXArray {
        if let moe = layer.mlp as? BailingV3MoE { return moe(x) }
        return (layer.mlp as! BailingV3MLP)(x)
    }

    private func timeComponent(_ label: String, reps: Int, _ body: () -> MLXArray) -> String {
        var builds = [Double](), gpus = [Double]()
        for _ in 0..<reps {
            let t = timed(body)
            builds.append(t.build)
            gpus.append(t.gpu)
        }
        let b = median(builds), g = median(gpus)
        return String(format: "%@: build %.2f ms + gpu %.2f ms = %.2f ms", label, b, g, b + g)
    }

    @Test("compiled decode matches eager on the fixture")
    func compiledMatchesEager() throws {
        guard let dir = ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] else { return }
        let url = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data)
        let model = BailingMoeV3Model(config)
        // The compiled path is for half-precision weights: load the fixture in bf16 like a
        // real load (the model's cast predicate keeps A_log / dt_bias / expert_bias float32).
        let raw = try MLX.loadArrays(url: url.appendingPathComponent("model.safetensors"))
        let predicate = model.castPredicate ?? { _ in true }
        var halfWeights = [String: MLXArray]()
        for (key, value) in raw {
            halfWeights[key] = predicate(key) ? value.asType(.bfloat16) : value
        }
        try model.update(parameters: ModuleParameters.unflattened(model.sanitize(weights: halfWeights)), verify: [.all])
        let ref = try MLX.loadArrays(url: url.appendingPathComponent("ref.safetensors"))
        let tokens = ref["tokens"]!

        let eager = try model.newCache(parameters: nil)
        let compiled = try model.newCache(parameters: nil)
        var e = model.model.forward(tokens[0..<7].reshaped(1, 7), cache: eager, useCompiledDecode: false)
        var c = model.model.forward(tokens[0..<7].reshaped(1, 7), cache: compiled, useCompiledDecode: true)
        for i in 7..<10 {
            e = model.model.forward(tokens[i..<(i + 1)].reshaped(1, 1), cache: eager, useCompiledDecode: false)
            c = model.model.forward(tokens[i..<(i + 1)].reshaped(1, 1), cache: compiled, useCompiledDecode: true)
        }
        let diff = MLX.abs(e - c).max().item(Float.self)
        let scale = MLX.abs(e).max().item(Float.self)
        print("bailing v3 compiled vs eager max |diff| = \(diff) (logits max \(scale)), segments \(model.compiledDecodeSegmentCount)")
        #expect(model.compiledDecodeSegmentCount >= 1)
        #expect(MLX.argMax(e, axis: -1).asArray(Int32.self) == MLX.argMax(c, axis: -1).asArray(Int32.self))
        #expect(diff <= 0.05 * max(1, scale), "compiled decode must stay within bf16 noise of the eager path")
    }

    @Test("decode step: eager vs compiled, CPU graph build vs GPU time, per layer type")
    func decodeTiming() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": "Write a long story about a lighthouse keeper."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        _ = try await container.perform { context -> [String] in
            let model = context.model as! BailingMoeV3Model
            let prompt = MLXArray(ids.map { Int32($0) }).reshaped(1, -1)
            var lines = [String(format: "compiled segments: %d", model.compiledDecodeSegmentCount)]
            for i in [0, 1, 2, 5, 6, 41] {
                let l = model.model.layers[i]
                lines.append("layer \(i): isLinear=\(l.isLinear) attention=\(type(of: l.attention)) mlp=\(type(of: l.mlp))")
            }
            lines += timeDecode(model: model, prompt: prompt, reps: 24)
            for l in lines { print("LING3-DECODE \(l)") }
            return lines
        }
    }

    /// Times the eager and the compiled single-token path on the same weights (separate
    /// caches, each fed its own greedy tokens) and compares their logits step by step.
    private func timeDecode(model: BailingMoeV3Model, prompt: MLXArray, reps: Int) -> [String] {
        let eager = try! model.newCache(parameters: nil)
        let compiled = try! model.newCache(parameters: nil)
        eval(model.model.forward(prompt, cache: eager, useCompiledDecode: false),
             model.model.forward(prompt, cache: compiled, useCompiledDecode: true))
        var token = 0
        var eBuild = [Double](), eGpu = [Double](), cBuild = [Double](), cGpu = [Double]()
        var maxDiff: Float = 0
        var sameArgMax = 0
        for step in 0..<(reps + 4) {
            let e = timed { model.model.forward(MLXArray(Int32(token)).reshaped(1, 1), cache: eager, useCompiledDecode: false) }
            let c = timed { model.model.forward(MLXArray(Int32(token)).reshaped(1, 1), cache: compiled, useCompiledDecode: true) }
            maxDiff = max(maxDiff, MLX.abs(e.2[0, -1] - c.2[0, -1]).max().item(Float.self))
            let aE = argMax(e.2[0, -1]).item(Int32.self)
            if aE == argMax(c.2[0, -1]).item(Int32.self) { sameArgMax += 1 }
            token = Int(aE)
            if step >= 4 {  // the first four only warm kernels / trace the compiled path
                eBuild.append(e.build)
                eGpu.append(e.gpu)
                cBuild.append(c.build)
                cGpu.append(c.gpu)
            }
        }
        let eMs = median(eBuild) + median(eGpu), cMs = median(cBuild) + median(cGpu)
        var lines = [String(
            format: "eager: build %.2f + gpu %.2f = %.2f ms/token (%.1f tok/s) | compiled: build %.2f + gpu %.2f = %.2f ms/token (%.1f tok/s) | logits max|eager-compiled| %.3e, same argmax %d/%d",
            median(eBuild), median(eGpu), eMs, 1000 / eMs, median(cBuild), median(cGpu), cMs, 1000 / cMs, maxDiff, sameArgMax, reps + 4)]
        // layer 0 (KDA + dense MLP), layer 2 (KDA + MoE) and the first MLA layer (MLA + MoE)
        let c2 = try! model.newCache(parameters: nil)
        eval(model.model.forward(prompt, cache: c2, useCompiledDecode: false))
        let h = model.model.wordEmbeddings(MLXArray(Int32(token)).reshaped(1, 1))
        eval(h)
        for i in [0, 2, model.model.layers.firstIndex { !$0.isLinear } ?? 5] {
            let layer = model.model.layers[i]
            let n = layer.inputLayerNorm(h)
            eval(n)
            let kind = (layer.attention is BailingV3KDA) ? "KDA" : "MLA"
            lines.append(timeComponent("layer \(i) \(kind) attention", reps: 8) { attention(layer, n, c2[i]) })
            let n2 = layer.postAttentionLayerNorm(h)
            eval(n2)
            let mlpKind = (layer.mlp is BailingV3MoE) ? "MoE" : "dense MLP"
            lines.append(timeComponent("layer \(i) \(mlpKind)", reps: 8) { mlp(layer, n2) })
        }
        return lines
    }

    @Test("prefill: tokens/s at several prompt lengths, and per layer type")
    func prefillTiming() async throws {
        guard let path = ProcessInfo.processInfo.environment["NOVA_LING3_MODEL"] else { return }
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: URL(fileURLWithPath: path), using: MLXEngine.tokenizerLoader)
        _ = try await container.perform { context -> [String] in
            let model = context.model as! BailingMoeV3Model
            var lines = [String]()
            for n in [128, 512, 2048] {
                let prompt = MLXArray((0..<n).map { Int32(100 + ($0 * 7919) % 150000) }).reshaped(1, -1)
                let cache = try model.newCache(parameters: nil)
                let t0 = DispatchTime.now()
                eval(model.model.forward(prompt, cache: cache, useCompiledDecode: false))
                let dt = ms(t0, DispatchTime.now())
                lines.append(String(format: "prefill %d tokens: %.0f ms -> %.0f tok/s", n, dt, Double(n) / dt * 1000))
            }
            let n = 512
            let prompt = MLXArray((0..<n).map { Int32(100 + ($0 * 7919) % 150000) }).reshaped(1, -1)
            let cache = try model.newCache(parameters: nil)
            let h = model.model.wordEmbeddings(prompt)
            eval(h)
            for i in [0, 2, model.model.layers.firstIndex { !$0.isLinear } ?? 5] {
                let layer = model.model.layers[i]
                let x = layer.inputLayerNorm(h)
                eval(x)
                let kind = (layer.attention is BailingV3KDA) ? "KDA" : "MLA"
                lines.append(timeComponent("prefill 512 layer \(i) \(kind) attention", reps: 3) {
                    attention(layer, x, cache[i])
                })
                let x2 = layer.postAttentionLayerNorm(h)
                eval(x2)
                let mlpKind = (layer.mlp is BailingV3MoE) ? "MoE" : "dense MLP"
                lines.append(timeComponent("prefill 512 layer \(i) \(mlpKind)", reps: 3) { mlp(layer, x2) })
            }
            for l in lines { print("LING3-PREFILL \(l)") }
            return lines
        }
    }
}
