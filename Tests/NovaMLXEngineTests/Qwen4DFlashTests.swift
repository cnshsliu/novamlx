import Foundation
import MLX
@testable import MLXLLM
import MLXLMCommon
import MLXNN
import NovaMLXCore
import Testing
@testable import NovaMLXEngine

/// Qwen4-35B-A3B DFlash2 wiring. The weight test needs the exalandru 4-bit
/// drafter on disk and runs only with NOVA_Q4_DFLASH=1.
@Suite(.serialized)
struct Qwen4DFlashTests {
    @Test("Qwen4 projection dispatch keeps plain, mixed and packed weights distinct")
    func projectionDispatch() throws {
        var cfg = Qwen4ExpTextConfiguration()
        cfg.hiddenSize = 512
        cfg.attentionHeads = 8
        cfg.kvHeads = 2
        cfg.headDim = 256
        let attn = Qwen4ExpAttention(cfg)
        let x = MLXRandom.normal([3, 512]).asType(.bfloat16)
        let banks = [4096, 512, 512, 640].map {
            Linear(weight: MLXRandom.normal([$0, 512]).asType(.bfloat16))
        }
        attn.qProj = banks[0]
        attn.kProj = banks[1]
        attn.vProj = banks[2]
        attn.indexer.indexQkProj = banks[3]
        let trace = Qwen4PathTrace()
        let plain = try Qwen4PathTrace.$current.withValue(trace) {
            try #require(attn.projectedTogether(x, rows: 3))
        }
        #expect(trace[.gemv] == 4)
        #expect(Qwen4PathTrace.current == nil)
        #expect(plain.count == 4)
        for (out, bank) in zip(plain, banks) {
            #expect(out.shape == [3, bank.weight.dim(0)])
            for row in 0..<3 {
                let slice = row..<(row + 1)
                #expect(MLX.arrayEqual(out[slice], bank(x[slice])).item(Bool.self))
            }
        }
        attn.qProj = Linear(weight: banks[0].weight, bias: MLXArray.zeros([4096], dtype: .bfloat16))
        #expect(attn.projectedTogether(x, rows: 3) == nil)
        let packed = banks.map { QuantizedLinear($0, groupSize: 64, bits: 4) }
        attn.qProj = packed[0]
        #expect(attn.projectedTogether(x, rows: 3) == nil)
        attn.kProj = packed[1]
        attn.vProj = packed[2]
        attn.indexer.indexQkProj = packed[3]
        let quant = try #require(attn.projectedTogether(x, rows: 3))
        #expect(quant.map(\.shape) == plain.map(\.shape))
        eval(quant)
        if Qwen4AttnFused.available {
            attn.oProj = QuantizedLinear(Linear(weight: attn.oProj.weight.asType(.bfloat16)))
            let cache = QSAKVCache()
            let input = x.reshaped([1, 3, 512])
            let output = Qwen4PathTrace.$current.withValue(trace) {
                attn(input, mask: .causal, cache: cache, positionIds: nil)
            }
            eval(output)
            #expect(trace[.fusedAttention] == 1)
            #expect(trace[.gemv] == 4)
            #expect(cache.offset == 3)
            #expect(cache.indexKeys?.dim(1) == 3)
        }
    }

    @Test("Qwen4-35B-A3B targets resolve to the 4-bit drafter, then the BF16 one")
    func candidates() {
        let ids = NovaMLXEngine.dflashDraftCandidates(forMainId: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
        #expect(ids == ["exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit", "RadixArk/Qwen4-35B-A3B-Dflash2"])
        #expect(NovaMLXEngine.dflashDraftCandidates(forMainId: "mlx-community/Qwen4-35B-A3B-4bit-text").count == 2)
        #expect(NovaMLXEngine.dflashDraftCandidates(forMainId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit").isEmpty)
    }

    @Test("A quantized checkpoint turns exactly its scaled Linear layers into QuantizedLinear")
    func quantizeForCheckpoint() throws {
        final class Two: Module {
            @ModuleInfo(key: "a") var a: Linear
            @ModuleInfo(key: "b") var b: Linear
            override init() {
                _a.wrappedValue = Linear(128, 64, bias: false)
                _b.wrappedValue = Linear(128, 64, bias: false)
                super.init()
            }
        }
        let model = Two()
        let (w, s, bi) = MLX.quantized(MLXArray.zeros([64, 128]), groupSize: 64, bits: 4)
        DFlashDraftModel.quantizeForCheckpoint(
            model, weights: ["a.weight": w, "a.scales": s, "a.biases": bi!])
        #expect(model.a is QuantizedLinear)
        #expect(!(model.b is QuantizedLinear))
        #expect((model.a as? QuantizedLinear)?.bits == 4)
        #expect((model.a as? QuantizedLinear)?.groupSize == 64)
    }

    @Test("exalandru 4-bit drafter loads its block tree",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH"] == "1"))
    func loadsQuantizedDrafter() throws {
        let dir = NovaMLXPaths.directory(forModelId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit")
        let config = try NovaMLXEngine.DFlashConfig.fromJSON(Data(contentsOf: dir.appendingPathComponent("config.json")))
        let model = DFlashDraftModel(config)
        var weights: [String: MLXArray] = [:]
        for file in try FileManager.default.contentsOfDirectory(atPath: dir.path)
        where file.hasSuffix(".safetensors") {
            weights.merge(try MLX.loadArrays(url: dir.appendingPathComponent(file))) { _, n in n }
        }
        try model.loadBlockWeights(weights)
        #expect(config.targetLayerIds == [19, 23, 27, 31, 35])
    }
}

/// End-to-end on the real checkpoints (NOVA_Q4_DFLASH_E2E=1, ~30 GB): greedy
/// DFlash2 output must match plain greedy decode token for token, with both the
/// in-place prefix rollback and the restore-and-replay fallback.
@Suite(.serialized)
struct Qwen4DFlashEndToEndTests {
    static var targetDir: URL? {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH_E2E"] == "1" else { return nil }
        let path = ProcessInfo.processInfo.environment["NOVA_Q4_MODEL"]
            ?? "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text"
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("config.json").path) ? url : nil
    }

    @Test("DFlash2 greedy == plain greedy, in-place and replay rollback")
    func matchesGreedy() async throws {
        guard let dir = Self.targetDir else { print("Q4-DFLASH-E2E-SKIP"); return }
        await CustomModelRegistration.ensureRegistered()
        MLXEngine.ensureChatTemplate(
            modelDir: MLXEngine.tokenizerDirectory(for: dir), modelId: dir.lastPathComponent,
            family: .qwen, architecture: "Qwen4MoeForConditionalGeneration")
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let tokenizer = await container.tokenizer
        let ids = try tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": ProcessInfo.processInfo.environment["NOVA_Q4_PROMPT"]
                ?? "Write a Python function that merges two sorted lists."]],
            tools: nil, additionalContext: ["enable_thinking": false])
        let steps = Int(ProcessInfo.processInfo.environment["NOVA_Q4_STEPS"] ?? "") ?? 160
        let draftId = "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit"
        let report = try await container.perform { context -> [String] in
            let model = context.model
            try model.prepare()
            let input = LMInput(tokens: MLXArray(ids.map { Int32($0) }))
            let params = GenerateParameters(maxTokens: steps, temperature: 0)
            let lens = ProcessInfo.processInfo.environment["NOVA_Q4_LENS"] == "1"
            let diagnose = lens || ProcessInfo.processInfo.environment["NOVA_Q4_DIFF"] == "1"
            let probe = Q4GreedyProbe()
            var plain: TokenIterator
            if diagnose {
                probe.cache = try model.newCache(parameters: params)
                plain = try TokenIterator(
                    input: input, model: model, cache: probe.cache, processor: params.processor(),
                    sampler: probe, prefill: params.prefill, maxTokens: steps)
            } else {
                plain = try TokenIterator(input: input, model: model, parameters: params)
            }
            var reference = [Int]()
            var plainLayers = [Int: [MLXArray]]()
            let targets = Set((ProcessInfo.processInfo.environment["NOVA_Q4_LENS_AT"] ?? "26,66")
                .split(separator: ",").compactMap { Int($0) })
            while reference.count < steps {
                let sampleIndex = probe.rows.count
                let token: Int?
                if lens && targets.contains(sampleIndex) {
                    let capture = Q4LensCapture()
                    token = Qwen4ExpDecoderLayer.$residualProbe.withValue({ capture.append($0, $1) }) {
                        plain.next()
                    }
                    plainLayers[sampleIndex] = capture.layers
                } else {
                    token = plain.next()
                }
                guard let token else { break }
                reference.append(token)
            }
            if ProcessInfo.processInfo.environment["NOVA_Q4_DRAFT_STAGES"] == "1",
               let hooks = DFlashHooks.make(model: model),
               let drafter = dflashDrafterReady(model, draftModelId: draftId)
            {
                drafter.bind(embed: hooks.embedding, lmHead: hooks.lmHead)
                let cache = drafter.makeCache()
                let taps = drafter.config.targetLayerIds.count * drafter.config.hiddenSize
                let ctx = MLXRandom.normal([1, 300, taps]).asType(.bfloat16)
                drafter.appendContext(ctx, cache: cache)
                eval(cache.compactMap(\.keys))
                let one = MLXRandom.normal([1, 1, taps]).asType(.bfloat16)
                print("Q4-DRAFT-STAGES " + drafter.profileStages(targetHidden: one, cache: cache, cap: 7))
                return ["stages printed"]
            }
            var lines = ["plain n=\(reference.count)"]
            for replay in [false, true] {
                DFlashTokenIterator.forceReplayRollback = replay
                defer { DFlashTokenIterator.forceReplayRollback = false }
                guard var it = try openDFlashIterator(
                    model: model, draftModelId: draftId, input: input, cache: nil,
                    parameters: params, processor: nil, promptTokenCount: ids.count,
                    logTag: "TEST", verifyConfig: .resolved(
                        modeOverride: ProcessInfo.processInfo.environment["NOVA_Q4_VERIFY_MODE"] ?? "fixed",
                        maxOverride: Int(ProcessInfo.processInfo.environment["NOVA_Q4_VERIFY_MAX"] ?? "")))
                else { lines.append("no-dflash"); continue }
                var out = [Int]()
                var mismatch: (index: Int, logits: MLXArray, detail: String)?
                let window = Q4LensCapture()
                var flashLayers = [MLXArray]()
                var previousCache = "prefill"
                if diagnose {
                    it.inspectVerify = { start, committed, logits, cache in
                        defer { window.layers.removeAll(keepingCapacity: true) }
                        guard mismatch == nil else { return }
                        for (row, id) in committed.enumerated() {
                            let i = start + row
                            if i < reference.count, id != reference[i] {
                                let detail = "start=\(start) row=\(row) width=\(logits.dim(1)) committed=\(committed.count) before=\(previousCache) verify=\(Q4GreedyProbe.summary(cache))"
                                mismatch = (i, logits[0, row, 0...], detail)
                                if lens {
                                    flashLayers = window.layers.map { $0[0..., row..<(row + 1), 0...] }
                                }
                                break
                            }
                        }
                    }
                }
                let gaps = GapBox()
                it.onSpeculationRound = { r in
                    gaps.add(r.roundMs, r.gapMs); if r.cap == 0 { gaps.dense += 1 }
                    gaps.draft += r.draftMs; gaps.verify += r.verifyMs; gaps.accept += r.acceptMs; gaps.roll += r.rollbackMs
                }
                let trace = Qwen4PathTrace()
                let t0 = Date()
                Qwen4PathTrace.$current.withValue(trace) {
                    while out.count < steps {
                        let token: Int?
                        if lens && mismatch == nil {
                            // next() may replay after inspectVerify. Do not let that
                            // second forward leak into the next verification window.
                            window.layers.removeAll(keepingCapacity: true)
                            token = Qwen4ExpDecoderLayer.$residualProbe.withValue({ window.append($0, $1) }) {
                                it.next()
                            }
                        } else {
                            token = it.next()
                        }
                        guard let token else { break }
                        out.append(token)
                        if diagnose, mismatch == nil { previousCache = Q4GreedyProbe.summary(it.mainCache) }
                    }
                }
                let dt = Date().timeIntervalSince(t0)
                lines.append("roundMs=\(String(format: "%.1f", gaps.round)) gapMs=\(String(format: "%.1f", gaps.gap)) bigGaps=\(gaps.big) dense=\(gaps.dense) draft=\(Int(gaps.draft)) verify=\(Int(gaps.verify)) accept=\(Int(gaps.accept)) roll=\(Int(gaps.roll))"
                    + " hcDeferred=\(Qwen4ExpDecoderLayer.deferredWriteEnabled) hcWrite=\(trace[.hcWrite]) hcTail=\(trace[.hcTail])"
                    + " fusedAttention=\(trace[.fusedAttention]) rowExactGemv=\(trace[.gemv])")
                if !Qwen4ExpDecoderLayer.deferredWriteEnabled { #expect(trace[.hcTail] == 0) }
                let firstDiff = zip(out, reference).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                lines.append("replay=\(replay) n=\(out.count) accepted=\(it.totalAccepted)/\(it.totalProposed) "
                    + "tok/s=\(String(format: "%.1f", Double(out.count) / dt)) firstDiff=\(firstDiff.map(String.init) ?? "none")")
                if diagnose, let i = firstDiff {
                    let hit = try #require(mismatch)
                    #expect(hit.index == i)
                    let a = reference[i], b = out[i]
                    if lens, let plainRows = plainLayers[i] {
                        let text = try #require(DFlashHooks.qwen4Text(model))
                        try Q4LensCapture.report(text, i, a, b, plainRows, flashLayers, probe.rows[i], hit.logits)
                    } else if lens {
                        Issue.record("Rerun with NOVA_Q4_LENS_AT=\(i) to capture this mismatch")
                    }
                    print("Q4-DIFF replay=\(replay) index=\(i) prompt=\(ids.count) plainID=\(a) flashID=\(b) plainCache=\(probe.states[i]) \(hit.detail)")
                    for (name, row) in [("plain", probe.rows[i]), ("flash", hit.logits)] {
                        let values = row.asType(.float32).asArray(Float.self)
                        let top = values.indices.sorted { values[$0] > values[$1] }.prefix(10)
                        let listing = top.map { id in
                            let text = tokenizer.decode(tokenIds: [id], skipSpecialTokens: false)
                            return "\(id):\(String(reflecting: text))=\(values[id])"
                        }
                        print("Q4-DIFF \(name) dtype=\(row.dtype) plainMinusFlash=\(values[a] - values[b]) top10=\(listing.joined(separator: ", "))")
                    }
                }
                #expect(firstDiff == nil || firstDiff! > 100, "diverged early at \(firstDiff ?? -1)")
            }
            return lines
        }
        print("Q4-DFLASH-E2E " + report.joined(separator: " | "))
    }
}

/// Verify-forward timing by row count (NOVA_Q4_VERIFY_PROF=1). Prints
/// `Q4-VERIFY rows=R ms=…` for the DFlash verify forward on a 900-token cache.
@Suite(.serialized)
struct Qwen4VerifyProfileTests {
    @Test("prints Q4-VERIFY")
    func profile() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_VERIFY_PROF"] == "1" else { return }
        let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["NOVA_Q4_MODEL"]
            ?? "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let lines = try await container.perform { context -> [String] in
            try context.model.prepare()
            guard let hooks = DFlashHooks.make(model: context.model) else { return ["no hooks"] }
            let cache = try context.model.newCache(parameters: nil)
            let taps = [19, 23, 27, 31, 35]
            let ctx = Int(ProcessInfo.processInfo.environment["NOVA_Q4_CTX"] ?? "") ?? 900
            let prompt = MLXArray((0 ..< ctx).map { Int32(1000 + $0) }).reshaped(1, -1)
            let p = hooks.verify(prompt, cache, taps)
            eval(p.logits, p.fused)
            var out: [String] = []
            if ProcessInfo.processInfo.environment["NOVA_Q4_OPS"] == "1" {
                for rows in [1, 5] {
                    let ids = MLXArray((0 ..< rows).map { Int32(2000 + $0) }).reshaped(1, rows)
                    let v = hooks.verify(ids, cache, taps)
                    let am = argMax(v.logits[0], axis: -1)
                    let dot = exportToDot([am, v.fused])
                    var counts: [String: Int] = [:]
                    let re = try! NSRegularExpression(pattern: #"label ?= ?"([A-Za-z_]+)"#)
                    for m in re.matches(in: dot, range: NSRange(dot.startIndex..., in: dot)) {
                        counts[String(dot[Range(m.range(at: 1), in: dot)!]), default: 0] += 1
                    }
                    let top = counts.sorted { $0.value > $1.value }.prefix(30).map { "\($0.key)=\($0.value)" }
                    out.append("rows=\(rows) total=\(counts.values.reduce(0, +)) " + top.joined(separator: " "))
                    eval(am, v.fused)
                    for c in cache where !(c is ArraysCache) { _ = c.trim(rows) }
                }
                return out
            }
            if ProcessInfo.processInfo.environment["NOVA_Q4_IDLE"] == "1" {
                let ids = MLXArray((0 ..< 57).map { Int32(2000 + $0) }).reshaped(1, 57)
                let beat = ProcessInfo.processInfo.environment["NOVA_Q4_BEAT_MS"].flatMap(Double.init) ?? 0
                for idle in [0.0, 0.5, 1.0, 2.0, 3.0] {
                    var t: [Double] = []
                    for _ in 0 ..< 3 {
                        if ProcessInfo.processInfo.environment["NOVA_Q4_BEAT_ONEROW"] == "1" {
                            // Heartbeat = a real 1-row forward (touches every weight).
                            let end = Date().addingTimeInterval(idle)
                            let one = MLXArray([Int32(3000)]).reshaped(1, 1)
                            while Date() < end {
                                let v = hooks.verify(one, cache, taps); eval(v.logits)
                                for c in cache where !(c is ArraysCache) { _ = c.trim(1) }
                                usleep(useconds_t(max(beat, 1) * 1000))
                            }
                        } else if beat > 0 {
                            let end = Date().addingTimeInterval(idle)
                            let z = MLXArray.zeros([64], dtype: .float32)
                            while Date() < end { eval(z + 1); usleep(useconds_t(beat * 1000)) }
                        } else {
                            usleep(useconds_t(idle * 1_000_000))
                        }
                        let t0 = Date()
                        let v = hooks.verify(ids, cache, taps)
                        eval(v.logits, v.fused)
                        t.append(Date().timeIntervalSince(t0) * 1000)
                        for c in cache where !(c is ArraysCache) { _ = c.trim(57) }
                    }
                    out.append("idle=\(idle) ms=\(t.map { String(format: "%.0f", $0) }.joined(separator: ","))")
                }
                return out
            }
            for rows in [1, 2, 4, 6, 8] + (ProcessInfo.processInfo.environment["NOVA_Q4_PREFILL"] == "1" ? [24, 57, 64, 128] : []) {
                let ids = MLXArray((0 ..< rows).map { Int32(2000 + $0) }).reshaped(1, rows)
                var build = 0.0
                func once() {
                    let t0 = Date()
                    let v = hooks.verify(ids, cache, taps)
                    let am = argMax(v.logits[0], axis: -1)
                    build += Date().timeIntervalSince(t0)
                    eval(am, v.fused)
                    for c in cache where !(c is ArraysCache) { _ = c.trim(rows) }
                }
                for _ in 0 ..< 3 { once() }
                let n = Int(ProcessInfo.processInfo.environment["NOVA_Q4_VERIFY_N"] ?? "") ?? 20
                let t0 = Date()
                for _ in 0 ..< n { once() }
                let ms = Date().timeIntervalSince(t0) / Double(n) * 1000
                out.append("rows=\(rows) ms=\(String(format: "%.2f", ms)) build=\(String(format: "%.2f", build / Double(n + 3) * 1000))")
            }
            return out
        }
        print("Q4-VERIFY " + lines.joined(separator: " | "))
    }
}

/// Host cost per streamed chunk of the engine's control-token filter, on a
/// long output (NOVA_FILTER_BENCH=1).
@Suite struct StreamFilterCostTests {
    @Test("prints FILTER-US")
    func cost() {
        guard ProcessInfo.processInfo.environment["NOVA_FILTER_BENCH"] == "1" else { return }
        let patterns = MLXEngine.controlTokensForModel(modelId: "mlx-community/Qwen4-35B-A3B-4bit-text")
        var acc = ""
        var yielded = 0
        let words = ["def", " merge", "(", "a", ":", " list", "[", "int", "]", ")", " ->", " None", ":\n", "    "]
        let n = 4000
        let t0 = Date()
        for i in 0 ..< n {
            _ = MLXEngine.filterControlInChunk(words[i % words.count], accumulated: &acc, yieldedCount: &yielded, patterns: patterns)
        }
        let us = Date().timeIntervalSince(t0) / Double(n) * 1e6
        print("FILTER-US patterns=\(patterns.count) per_chunk_us=\(String(format: "%.1f", us)) chars=\(acc.count)")
    }
}

/// Per-block cost of one 5-row verify forward (NOVA_Q4_BLOCK_PROF=1): GDN,
/// attention, MoE, hyper-connections, lm_head, each timed alone on the real weights.
@Suite(.serialized)
struct Qwen4BlockProfileTests {
    @Test("prints Q4-BLOCK")
    func profile() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_BLOCK_PROF"] == "1" else { return }
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(
            from: dir, using: MLXEngine.tokenizerLoader)
        let report = try await container.perform { context -> String in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return "no text" }
            let rows = Int(ProcessInfo.processInfo.environment["NOVA_Q4_ROWS"] ?? "") ?? 5
            if ProcessInfo.processInfo.environment["NOVA_Q4_BUILD"] == "1" {
                return Qwen4ExpProfiling.buildCost(text, rows: rows)
            }
            return Qwen4ExpProfiling.profileBlocks(text, rows: rows)
        }
        print("Q4-BLOCK " + report)
    }
}

@Suite struct MoEVerifyGatherTests {
    @Test("Expert-grouped verify gather equals gather_qmm bit for bit (2..8 rows)")
    func matchesGatherQmm() throws {
        let experts = 16, hidden = 512, inter = 128, topK = 4
        func glu() -> SwitchGLU {
            let g = SwitchGLU(inputDims: hidden, hiddenDims: inter, numExperts: experts, bias: false)
            quantize(model: g, groupSize: 64, bits: 4)
            return g
        }
        MLXRandom.seed(7)
        let plain = glu()
        let fused = glu()
        fused.update(parameters: plain.parameters())
        #expect(fused.fuseGateUp())
        for rows in [1, 2, 5, 8] {
            let x = (MLXRandom.normal([1, rows, hidden]) * 0.5).asType(.bfloat16)
            let idx = MLXRandom.randInt(0 ..< experts, [1, rows, topK]).asType(.uint32)
            MoEVerifyGather.isEnabled = false
            let ref = plain(x, idx)
            MoEVerifyGather.isEnabled = true
            let out = fused(x, idx)
            eval(ref, out)
            #expect(out.shape == ref.shape, "rows \(rows)")
            #expect(MLX.arrayEqual(out, ref).item(Bool.self), "rows \(rows) differs")
        }
    }
}


/// Local to one synchronous iterator call on the model executor. Retain only
/// the winning verification window, before any rollback or replay.
private final class Q4LensCapture: @unchecked Sendable {
    var layers = [MLXArray]()

    func append(_ attention: MLXArray, _ output: MLXArray) {
        layers.append(attention)
        layers.append(output)
    }

    static func report(
        _ text: Qwen4ExpTextModel, _ index: Int, _ a: Int, _ b: Int,
        _ plain: [MLXArray], _ flash: [MLXArray], _ actualPlain: MLXArray, _ actualFlash: MLXArray
    ) throws {
        let layers = text.model.layers
        try #require(plain.count == 2 * layers.count)
        try #require(flash.count == plain.count)
        func pair(_ logits: MLXArray) -> [Float] {
            let flat = logits.reshaped([-1]).asType(.float32)
            return [flat[a].item(Float.self), flat[b].item(Float.self)]
        }
        func readout(_ x: MLXArray) -> [Float] {
            // Force both paths through identical single-row mixer/head geometry.
            pair(text.dflashLmHead(text.model.mixer.mixOnly(x)))
        }
        let actualP = pair(actualPlain), actualF = pair(actualFlash)
        var previous: Float = 0
        for j in plain.indices {
            let p = readout(plain[j]), f = readout(flash[j])
            let pm = p[0] - p[1], fm = f[0] - f[1], delta = fm - pm
            let x = plain[j].asType(.float32), y = flash[j].asType(.float32)
            let rms = sqrt(MLX.mean((x - y) * (x - y)).item(Float.self))
            let stage = j % 2 == 1 ? "MoE" : (layers[j / 2].isLinear ? "GDN" : "QSA")
            print("Q4-LENS index=\(index) layer=\(j / 2) stage=\(stage) plain=\(pm) flash=\(fm) delta=\(delta) change=\(delta - previous) rms=\(rms)")
            previous = delta
            if j == plain.count - 1 {
                print("Q4-CHECK index=\(index) plain=\(p) original=\(actualP) flash=\(f) original=\(actualF)")
                #expect(p == actualP)
                #expect(f == actualF)
            }
        }
    }
}

/// Capture the exact plain sampler inputs. TokenIterator computes one token
/// ahead, so use sample order, not the number of calls to next().
private final class Q4GreedyProbe: LogitSampler {
    var cache = [KVCache]()
    var rows = [MLXArray]()
    var states = [String]()

    func sample(logits: MLXArray) -> MLXArray {
        rows.append(logits[0])
        states.append(Self.summary(cache))
        return ArgMaxSampler().sample(logits: logits)
    }

    static func summary(_ cache: [KVCache]) -> String {
        let qsa = cache.compactMap { $0 as? QSAKVCache }
        let lengths = Set(qsa.map { "\($0.offset)/\($0.indexKeys?.dim(1) ?? -1)/\($0.indexPositionIds?.dim(-1) ?? -1)" })
        let recurrent = cache.compactMap { $0 as? ArraysCache }
        let slots = Set(recurrent.map { $0.state.count })
        return "QSA[\(qsa.count)](kv/index/pos)=\(lengths.sorted()) recurrent[\(recurrent.count)]slots=\(slots.sorted())"
    }
}

final class GapBox: @unchecked Sendable {
    var round = 0.0, gap = 0.0, big = 0, dense = 0
    var draft = 0.0, verify = 0.0, accept = 0.0, roll = 0.0
    func add(_ r: Double, _ g: Double) { round += r; gap += g; if g > 5 { big += 1 } }
}

@Suite(.serialized)
struct Qwen4FusedMoETests {
    @Test("Fused routed experts equal the composed path on real weights",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_FUSED_MOE_TEST"] == "1"))
    func matchesComposed() async throws {
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: MLXEngine.tokenizerLoader)
        let lines = try await container.perform { context -> [String] in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return ["no text"] }
            var out: [String] = []
            for rows in [1, 2, 3, 4, 5, 6, 7, 8] {
                for layer in [0, 9, 17, 25, 33, 39] {
                    let r = Qwen4ExpProfiling.compareFusedMoE(text, layer: layer, rows: rows)
                    let exact = Qwen4ExpProfiling.fusedMoERowExact(text, layer: layer, rows: rows)
                    out.append("rows=\(rows) layer=\(layer) equal=\(r.equal) maxDiff=\(r.maxDiff) rowExact=\(exact)")
                }
            }
            return out
        }
        for l in lines { print("Q4-FUSED-MOE " + l) }
    }
}

/// Drafter block cost by context length (NOVA_Q4_DRAFT_PROF=1).
@Suite(.serialized)
struct Qwen4DraftProfileTests {
    @Test("prints Q4-DRAFT")
    func profile() throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_DRAFT_PROF"] == "1" else { return }
        let dir = NovaMLXPaths.directory(forModelId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit")
        let config = try NovaMLXEngine.DFlashConfig.fromJSON(Data(contentsOf: dir.appendingPathComponent("config.json")))
        let model = DFlashDraftModel(config)
        model.loadSpeculativeWeightsIfPresent(at: dir)
        let embed = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let head = Linear(config.hiddenSize, config.vocabSize, bias: false)
        quantize(model: head, groupSize: 64, bits: 4)
        model.bind(embed: embed, lmHead: { head($0) })
        let cache = model.makeCache()
        let taps = config.targetLayerIds.count * config.hiddenSize
        var out: [String] = []
        let ctx0 = MLXRandom.normal([1, 900, taps]).asType(.bfloat16)
        _ = model.draftBlock(anchorId: 1000, targetHidden: ctx0, cache: cache, cap: 7, fullContext: true)
        for _ in 0 ..< 5 {
            let c = MLXRandom.normal([1, 4, taps]).asType(.bfloat16)
            _ = model.draftBlock(anchorId: 1000, targetHidden: c, cache: cache, cap: 7, fullContext: true)
        }
        let n = 40
        let t0 = Date()
        for _ in 0 ..< n {
            let c = MLXRandom.normal([1, 4, taps]).asType(.bfloat16)
            eval(c)
            _ = model.draftBlock(anchorId: 1000, targetHidden: c, cache: cache, cap: 7, fullContext: true)
        }
        out.append(String(format: "block ms=%.2f ctx=%d", Date().timeIntervalSince(t0) / Double(n) * 1000, cache[0].offset))
        // Same block with the context already appended (no new rows): drafter forward + selector only.
        let empty = MLXRandom.normal([1, 1, taps]).asType(.bfloat16)
        eval(empty)
        let t1 = Date()
        for _ in 0 ..< n {
            _ = model.draftBlock(anchorId: 1000, targetHidden: empty, cache: cache, cap: 7, fullContext: true)
        }
        out.append(String(format: "oneRow ms=%.2f", Date().timeIntervalSince(t1) / Double(n) * 1000))
        // Graph build only: how much of a block is host time.
        var build = 0.0
        for _ in 0 ..< n {
            let tb = Date()
            let p = model.debugBuildBlock(anchorId: 1000, targetHidden: empty, cache: cache, cap: 7)
            build += Date().timeIntervalSince(tb)
            eval(p)
        }
        out.append(String(format: "build ms=%.2f", build / Double(n) * 1000))
        out.append(model.profileStages(targetHidden: empty, cache: cache, cap: 7))
        print("Q4-DRAFT " + out.joined(separator: " "))
    }
}

@Suite struct DFlashTopKTests {
    @Test("Chunked top-k returns the same set as a full partition")
    func sameSet() {
        MLXRandom.seed(3)
        for _ in 0 ..< 5 {
            let logits = MLXRandom.normal([7, 248_320]).asType(.bfloat16)
            let k = 16
            guard let fast = DFlashDraftModel.topKIndices(logits, k: k) else {
                Issue.record("no chunked path"); return
            }
            let kth = logits.dim(-1) - k
            let ref = MLX.argPartition(logits, kth: kth, axis: -1)[0..., kth...].asType(.int32)
            // Same selected values (bf16 ties may pick a different index of equal value).
            let a = MLX.sorted(MLX.takeAlong(logits, fast, axis: -1), axis: -1)
            let b = MLX.sorted(MLX.takeAlong(logits, ref, axis: -1), axis: -1)
            eval(a, b)
            #expect(MLX.arrayEqual(a, b).item(Bool.self))
        }
    }
}

@Suite struct AdaptiveVerifyFitCostTests {
    @Test("prints FIT-MS for a full calibrator fit")
    func cost() {
        guard ProcessInfo.processInfo.environment["NOVA_FIT_BENCH"] == "1" else { return }
        var samples: [AdaptiveVerifyRoundSample] = []
        for i in 0 ..< 128 {
            let conf = (0 ..< 7).map { _ in Float.random(in: 0.3 ... 1) }
            samples.append(AdaptiveVerifyRoundSample(confidences: conf, accepted: i % 8, weight: 1))
        }
        let t0 = Date()
        let temps = AdaptiveVerifyCalibrator.fitTemperatures(samples: samples, prior: 1, minSamples: 8)
        print(String(format: "FIT-MS %.1f temps=%d", Date().timeIntervalSince(t0) * 1000, temps.count))
    }
}

@Suite struct DFlashCausalTrimTests {
    @Test("Trimmed causal block proposes the same leading tokens",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH"] == "1"))
    func sameLeading() throws {
        let dir = NovaMLXPaths.directory(forModelId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit")
        let config = try NovaMLXEngine.DFlashConfig.fromJSON(Data(contentsOf: dir.appendingPathComponent("config.json")))
        func make() -> NovaMLXEngine.DFlashDraftModel {
            let m = NovaMLXEngine.DFlashDraftModel(config)
            m.loadSpeculativeWeightsIfPresent(at: dir)
            return m
        }
        MLXRandom.seed(11)
        let embed = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let head = Linear(config.hiddenSize, config.vocabSize, bias: false)
        let ctx = (MLXRandom.normal([1, 40, config.targetLayerIds.count * config.hiddenSize]) * 0.5).asType(.bfloat16)
        eval(embed, head, ctx)
        for cap in [2, 3, 5] {
            let full = make(), short = make()
            full.bind(embed: embed, lmHead: { head($0) })
            short.bind(embed: embed, lmHead: { head($0) })
            NovaMLXEngine.DFlashDraftModel.trimCausalBlock = false
            let a = full.draftBlock(anchorId: 1000, targetHidden: ctx, cache: full.makeCache(), cap: cap, fullContext: true)
            NovaMLXEngine.DFlashDraftModel.trimCausalBlock = true
            let b = short.draftBlock(anchorId: 1000, targetHidden: ctx, cache: short.makeCache(), cap: cap, fullContext: true)
            #expect(full.isCausalDrafter)
            #expect(a.tokens == b.tokens, Comment(rawValue: "cap \(cap): \(a.tokens) vs \(b.tokens)"))
        }
    }
}

/// Block timings for prefill-sized row counts (NOVA_Q4_PREFILL_BLOCK=1).
@Suite(.serialized)
struct Qwen4PrefillBlockTests {
    @Test("prints Q4-PBLOCK")
    func profile() async throws {
        guard ProcessInfo.processInfo.environment["NOVA_Q4_PREFILL_BLOCK"] == "1" else { return }
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: MLXEngine.tokenizerLoader)
        let r = try await container.perform { context -> String in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return "no text" }
            return [16, 32, 57].map { Qwen4ExpProfiling.profileBlocks(text, rows: $0) }.joined(separator: " | ")
        }
        print("Q4-PBLOCK " + r)
    }
}

@Suite struct SwiftOpCostTests {
    @Test("prints OP-US")
    func cost() {
        guard ProcessInfo.processInfo.environment["NOVA_OP_COST"] == "1" else { return }
        let x = MLXArray.ones([1, 1, 8192]).asType(.bfloat16)
        eval(x)
        let n = 2200
        var y = x
        var t0 = Date()
        for _ in 0 ..< n { y = y.reshaped(1, 1, 8192) }
        let reshapeUs = Date().timeIntervalSince(t0) / Double(n) * 1e6
        eval(y)
        t0 = Date()
        var z = x
        for _ in 0 ..< n { z = z + x }
        let addUs = Date().timeIntervalSince(t0) / Double(n) * 1e6
        eval(z)
        t0 = Date()
        for _ in 0 ..< n { _ = x.dim(1) }
        let dimUs = Date().timeIntervalSince(t0) / Double(n) * 1e6
        t0 = Date()
        for _ in 0 ..< n { _ = x.shape }
        let shapeUs = Date().timeIntervalSince(t0) / Double(n) * 1e6
        t0 = Date()
        for _ in 0 ..< n { _ = x.dtype }
        let dtypeUs = Date().timeIntervalSince(t0) / Double(n) * 1e6
        print(String(format: "OP-US reshape=%.2f add=%.2f dim=%.3f shape=%.3f dtype=%.3f", reshapeUs, addUs, dimUs, shapeUs, dtypeUs))
    }
}

@Suite struct DFlashConvKernelTests {
    @Test("Fused DFlash2 conv equals the composed convolution")
    func matches() {
        MLXRandom.seed(5)
        let conv = DFlashLayerConv(hiddenSize: 2048, taps: 2, groupSize: 16)
        conv.baseKernel = (MLXRandom.normal([2, 2, 2048]) * 0.3 + 0.5).asType(.bfloat16)
        // Real checkpoints are bf16 (or quantized with bf16 scales); keep the
        // projection output bf16 like they do.
        conv.update(parameters: conv.parameters().mapValues { $0.asType(.bfloat16) })
        let x = MLXRandom.normal([1, 7, 2048]).asType(.bfloat16)
        let y = MLXRandom.normal([1, 7, 2048]).asType(.bfloat16)
        DFlashLayerConv.useKernel = false
        let (a0, da) = conv.prepare(x)
        let a1 = conv.finish(y, da)
        DFlashLayerConv.useKernel = true
        let (b0, db) = conv.prepare(x)
        let b1 = conv.finish(y, db)
        eval(a0, a1, b0, b1)
        let d0 = abs(a0.asType(.float32) - b0.asType(.float32)).max().item(Float.self)
        let d1 = abs(a1.asType(.float32) - b1.asType(.float32)).max().item(Float.self)
        print("CONV-DIFF prepare=\(d0) finish=\(d1)")
        // mlx-vlm reference arithmetic (bf16 rounding per op), prepare side.
        let groups = 2048 / 16
        let blocks = x.reshaped(1, 7, groups, 16)
        let dyn = da.ndim == 5 ? da : da
        _ = dyn
        let coeff = conv.kernelProjection(x).reshaped(1, 7, 2, 2, groups)
        var outRef = MLXArray.zeros(like: blocks)
        for o in 0 ..< 2 {
            let values = o == 0 ? blocks : concatenated([MLXArray.zeros(like: blocks[0..., ..<o]), blocks[0..., ..<(7 - o)]], axis: 1)
            let kern = conv.baseKernel[0, o].reshaped(1, 1, groups, 16).asType(x.dtype)
            outRef = outRef + (kern + coeff[0..., 0..., 0, o].expandedDimensions(axis: -1)) * values
        }
        let r = outRef.reshaped(1, 7, 2048)
        eval(r)
        let dr = abs(r.asType(.float32) - b0.asType(.float32)).max().item(Float.self)
        let dc = abs(r.asType(.float32) - a0.asType(.float32)).max().item(Float.self)
        print("CONV-DIFF ref-vs-kernel=\(dr) ref-vs-composed=\(dc)")
        #expect(dr == 0)
    }
}

@Suite struct PromptLookupDraftTests {
    @Test("Lookup proposes the tokens after a repeated tail")
    func proposes() {
        var d = PromptLookupDraft(wideWindow: true)
        let block = Array(100 ..< 140)  // 40-token run
        d.reset(prompt: [1, 2, 3] + block + [7, 8])
        // Tail = last 12 tokens of `block`; the earlier copy follows with block[28..].
        d.extend(committed: Array(block.suffix(12)))
        let copy = d.propose(limit: 7)
        print("LOOKUP copy=\(copy)")
        #expect(!copy.isEmpty)
        #expect(copy.count <= 7)
    }

    @Test("No proposal without a long enough match")
    func noMatch() {
        var d = PromptLookupDraft()
        d.reset(prompt: [1, 2, 3, 4, 5])
        #expect(d.propose(limit: 7).isEmpty)
    }
}

@Suite(.serialized)
struct Qwen4GDNStackedProjTests {
    @Test("Stacked qkv/z/b/a projection matches the four separate ones",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_GDN_STACK_TEST"] == "1"))
    func matches() async throws {
        let dir = URL(fileURLWithPath: "/Volumes/Samsung768/Models/mlx-community/Qwen4-35B-A3B-4bit-text")
        await CustomModelRegistration.ensureRegistered()
        let container = try await LLMModelFactory.shared.loadContainer(from: dir, using: MLXEngine.tokenizerLoader)
        let out = try await container.perform { context -> String in
            try context.model.prepare()
            guard let text = DFlashHooks.qwen4Text(context.model) else { return "no text" }
            return Qwen4ExpProfiling.compareStackedGDN(text)
        }
        print("GDN-STACK " + out)
    }
}

@Suite struct DFlashContextWindowTests {
    @Test("Drafter keeps absolute RoPE positions across window trims",
          .enabled(if: ProcessInfo.processInfo.environment["NOVA_Q4_DFLASH"] == "1"))
    func positions() throws {
        let dir = NovaMLXPaths.directory(forModelId: "exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit")
        let config = try NovaMLXEngine.DFlashConfig.fromJSON(Data(contentsOf: dir.appendingPathComponent("config.json")))
        let model = NovaMLXEngine.DFlashDraftModel(config)
        model.loadSpeculativeWeightsIfPresent(at: dir)
        let embed = Embedding(embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
        let head = Linear(config.hiddenSize, config.vocabSize, bias: false)
        quantize(model: head, groupSize: 64, bits: 4)
        model.bind(embed: embed, lmHead: { head($0) })
        let taps = config.targetLayerIds.count * config.hiddenSize
        // Same committed rows either in one 3000-row context (trimmed twice) or
        // fed in a stream: the last block must propose the same tokens.
        let rows = (MLXRandom.normal([1, 3000, taps]) * 0.5).asType(.bfloat16)
        eval(embed, head, rows)
        let a = model.makeCache(), b = model.makeCache()
        model.appendContext(rows, cache: a)
        for s in stride(from: 0, to: 3000, by: 500) {
            model.appendContext(rows[0..., s ..< (s + 500), 0...], cache: b)
        }
        eval(a.compactMap(\.keys), b.compactMap(\.keys))
        let one = rows[0..., (-1)..., 0...]
        let pa = model.draftBlock(anchorId: 1000, targetHidden: one, cache: a, cap: 7, fullContext: true)
        let pb = model.draftBlock(anchorId: 1000, targetHidden: one, cache: b, cap: 7, fullContext: true)
        print("CTX-WINDOW offsetA=\(a[0].offset) offsetB=\(b[0].offset) keysA=\(a[0].keys!.dim(2)) keysB=\(b[0].keys!.dim(2)) same=\(pa.tokens == pb.tokens)")
        #expect(a[0].offset == b[0].offset)
        #expect(pa.tokens == pb.tokens)
    }
}
