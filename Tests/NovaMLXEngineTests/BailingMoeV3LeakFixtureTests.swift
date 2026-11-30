import Foundation
import Testing
import MLX
import MLXLMCommon
import MLXNN
@testable import NovaMLXEngine

/// Manual diagnostic: what does a compiled-decode cycle of Ling 3.x leave behind?
///
/// Findings (2026-11-29/30, see `[ReleaseTrace]` in MLXEngine.unloadModel):
/// - Eager decode never leaves anything behind.
/// - A bare `compile` closure that captures a weight — single, chained, called
///   repeatedly — never leaves anything behind either.
/// - The full `decodeStep` does, intermittently: 0–5 units of ~0.8 MB per cycle
///   with this fixture (on the real model ~10 GB per load/unload cycle from the
///   second load on). The units are not any one compiled segment: every
///   `CompiledDecodeSegmentCache` segment is erased (registry empty), clearing
///   MLX's whole compile cache frees nothing, no model object survives (`heap`),
///   and a dummy eval on the MLX thread frees nothing.
/// - `heap` on a leaking process: ~2000 lazy ArrayDesc, ~300 Data (the
///   weights), ~136 Compiled, 95 fast::RMSNorm and 10 fast::CustomKernel
///   primitives alive with no Swift MLXArray/container/cache holding them;
///   `leaks --trace` roots them in thread stacks and Metal driver blocks.
/// - Ruled out by experiment: compile cache, encoder temporaries, the
///   command-buffer completion handler's captures (patched to clear them: no
///   change), autorelease pools, async frame retention, unevaluated split
///   siblings (splitDropProbe), cross-thread streams, release vs drop order.
/// - On Ling-3.2-air the residue is an exact multiple of 9936 MiB = one
///   6-layer MoE segment's weights minus the router gate and shared experts;
///   segments 1-6 each leak at most once (max 6 units = 59.7 GB observed),
///   the dense-layer segment 0 never.
///
/// `BAILING_V3_FIXTURE=/tmp/ling32/fixture swift test --filter BailingMoeV3LeakFixtureTests`
@Suite("Ling 3.x fixture leak cycles", .serialized)
struct BailingMoeV3LeakFixtureTests {
    private static func mb(_ bytes: Int) -> String { String(format: "%.1f MB", Double(bytes) / 1e6) }

    private static func loadFixture() throws -> BailingMoeV3Model {
        let dir = ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"]!
        let url = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: url.appendingPathComponent("config.json"))
        let config = try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data)
        let model = BailingMoeV3Model(config)
        let raw = try MLX.loadArrays(url: url.appendingPathComponent("model.safetensors"))
        let predicate = model.castPredicate ?? { _ in true }
        var halfWeights = [String: MLXArray]()
        for (key, value) in raw {
            halfWeights[key] = predicate(key) ? value.asType(.bfloat16) : value
        }
        try model.update(
            parameters: ModuleParameters.unflattened(model.sanitize(weights: halfWeights)), verify: [.all])
        return model
    }

    /// Random bf16 weights with a minimal config: the leaked byte counts are exact,
    /// so they can be matched against the parameter table printed alongside.
    @Test("which exact byte sizes does a compiled decode leave behind")
    func unitProbe() async throws {
        guard ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] != nil else { return }
        await CustomModelRegistration.ensureRegistered()
        let base: [String: Any] = [
            "model_type": "bailing_hybrid", "vocab_size": 101, "hidden_size": 64,
            "intermediate_size": 96, "moe_intermediate_size": 48,
            "moe_shared_expert_intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "num_experts": 4,
            "num_experts_per_tok": 2, "num_shared_experts": 1, "first_k_dense_replace": 2,
            "n_group": 2, "topk_group": 1, "routed_scaling_factor": 2.5,
            "layer_group_size": 99, "head_dim": 16, "q_lora_rank": NSNull(),
            "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8,
            "v_head_dim": 16, "short_conv_kernel_size": 4, "kda_lower_bound": -5.0,
            "kda_safe_gate": true, "no_kda_lora": true, "rms_norm_eps": 1e-06,
            "rope_theta": 6000000.0, "max_position_embeddings": 4096, "rope_interleave": true,
            "tie_word_embeddings": false,
        ]

        func probe(_ label: String, cycles: Int, _ mutate: (inout [String: Any]) -> Void) async throws {
            var cfg = base
            mutate(&cfg)
            let config = try JSONDecoder.json5().decode(
                BailingMoeV3Configuration.self, from: JSONSerialization.data(withJSONObject: cfg))
            // Parameter table once.
            do {
                let m = BailingMoeV3Model(config)
                let rows = m.parameters().flattened().map { (key: $0.0, bytes: $0.1.nbytes) }
                    .sorted { $0.bytes > $1.bytes }
                print("UNIT \(label) params (top 12): " + rows.prefix(12).map { "\($0.0)=\($0.1)" }.joined(separator: " "))
            }
            var previous = Memory.activeMemory
            var deltas: [Int] = []
            for _ in 1...cycles {
                var model: BailingMoeV3Model? = BailingMoeV3Model(config)
                let predicate = model!.castPredicate ?? { _ in true }
                var half = [String: MLXArray]()
                for (key, value) in model!.parameters().flattened() {
                    half[key] = predicate(key) ? value.asType(.bfloat16) : value
                }
                try model!.update(
                    parameters: ModuleParameters.unflattened(model!.sanitize(weights: half)), verify: [])
                eval(model!.parameters().flattened().map { $0.1 })
                MLXGPUExecutor.shared.sync {
                    autoreleasepool {
                        let cache = try! model!.newCache(parameters: nil)
                        var out = model!(MLXArray([1, 2, 3, 4]).reshaped(1, 4), cache: cache)
                        eval(out)
                        out = model!.model.forward(MLXArray(Int32(5)).reshaped(1, 1), cache: cache, useCompiledDecode: true)
                        eval(out)
                        (model! as any CompiledDecodeReporting).releaseCompiledDecode()
                    }
                }
                model = nil
                Memory.clearCache()
                try? await Task.sleep(nanoseconds: 200_000_000)
                deltas.append(Memory.activeMemory - previous)
                previous = Memory.activeMemory
            }
            print("UNIT \(label) deltas bytes: \(deltas)")
        }

        try await probe("2 layers KDA dense", cycles: 12) {
            $0["num_hidden_layers"] = 2
            $0["layer_group_size"] = 99
            $0["first_k_dense_replace"] = 2
        }
        try await probe("2 layers KDA, layer1 MoE 4 experts", cycles: 12) {
            $0["num_hidden_layers"] = 2
            $0["layer_group_size"] = 99
            $0["first_k_dense_replace"] = 1
            $0["num_experts"] = 4
            $0["num_experts_per_tok"] = 2
            $0["moe_intermediate_size"] = 48
        }
        // The fixture's own layout: 7 layers, MLA at 2/5/6, dense MLP in 0/1, 16 experts elsewhere.
        try await probe("7 layers like the fixture", cycles: 16) {
            $0["vocab_size"] = 256
            $0["hidden_size"] = 128
            $0["intermediate_size"] = 192
            $0["moe_intermediate_size"] = 64
            $0["moe_shared_expert_intermediate_size"] = 64
            $0["num_hidden_layers"] = 7
            $0["num_experts"] = 16
            $0["num_experts_per_tok"] = 4
            $0["first_k_dense_replace"] = 2
            $0["layer_group_size"] = 3
            $0["head_dim"] = 32
            $0["kv_lora_rank"] = 64
            $0["qk_nope_head_dim"] = 32
            $0["qk_rope_head_dim"] = 16
            $0["v_head_dim"] = 32
        }
        if ProcessInfo.processInfo.environment["NOVA_TEST_PAUSE"] != nil {
            try? "\(getpid())".write(toFile: "/tmp/ling32/pause.pid", atomically: true, encoding: .utf8)
            print("UNIT pausing 240s for heap inspection, pid \(getpid())")
            fflush(stdout)
            try? await Task.sleep(nanoseconds: 240_000_000_000)
        }
    }

    private static func decodeOnce(
        _ model: BailingMoeV3Model, compiled: Bool, release: Bool, steps: Int
    ) {
        let tokens = MLXArray([1, 2, 3, 4, 5, 6, 7])
        MLXGPUExecutor.shared.sync {
            // The MLX pthread has no autorelease pool of its own.
            autoreleasepool {
                let cache = try! model.newCache(parameters: nil)
                var out = model(tokens[0..<7].reshaped(1, 7), cache: cache)
                eval(out)
                for _ in 0..<steps {
                    out = model.model.forward(
                        MLXArray(Int32(5)).reshaped(1, 1), cache: cache, useCompiledDecode: compiled)
                    eval(out)
                }
                if release { (model as any CompiledDecodeReporting).releaseCompiledDecode() }
            }
        }
    }

    /// Bare MLX: do unevaluated multi-output arrays (siblings hold each other by
    /// shared_ptr) leak when they are dropped without ever being evaluated?
    @Test("dropped unevaluated split outputs")
    func splitDropProbe() throws {
        guard ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] != nil else { return }
        func run(label: String, evaluateFirst: Bool) {
            MLXGPUExecutor.shared.sync {
                autoreleasepool {
                    var previous = Memory.activeMemory
                    var deltas: [Int] = []
                    for _ in 0..<6 {
                        for _ in 0..<20 {
                            let parts = MLX.split(MLXArray.zeros([2, 2048, 2048], dtype: .float32), indices: [1], axis: 0)
                            if evaluateFirst { eval(parts) }
                            _ = parts
                        }
                        Memory.clearCache()
                        deltas.append(Memory.activeMemory - previous)
                        previous = Memory.activeMemory
                    }
                    print("SPLIT-PROBE \(label): growth per 20 splits \(deltas.map { Self.mb($0) })")
                }
            }
        }
        run(label: "dropped unevaluated", evaluateFirst: false)
        run(label: "evaluated then dropped", evaluateFirst: true)
    }

    @Test("compiled decode cycles leave arrays behind, eager and bare compile do not")
    func leakCycles() async throws {
        guard ProcessInfo.processInfo.environment["BAILING_V3_FIXTURE"] != nil else { return }
        await CustomModelRegistration.ensureRegistered()

        /// One load / decode / drop cycle; `afterDrop` is measured with the model gone,
        /// the cache cleared and a probe eval run on the MLX thread.
        func cycle(compiled: Bool, release: Bool, steps: Int = 3) async throws -> Int {
            var model: BailingMoeV3Model? = try Self.loadFixture()
            // A synchronous, non-nested function: its frame (and every MLXArray
            // temporary in it) is gone when it returns, unlike an async frame.
            Self.decodeOnce(model!, compiled: compiled, release: release, steps: steps)
            model = nil
            Memory.clearCache()
            try? await Task.sleep(nanoseconds: 200_000_000)
            let afterDrop = Memory.activeMemory
            // Probe 1: an array created on this (test) thread, i.e. on the same stream
            // as the model's arrays, evaluated on the MLX thread.
            let sameStream = MLXArray.zeros([1])
            MLXGPUExecutor.shared.sync { eval(sameStream) }
            let afterSameStream = Memory.activeMemory
            // Probe 2: an array created on the MLX thread (its own default stream).
            MLXGPUExecutor.shared.sync { eval(MLXArray.zeros([1])) }
            let afterProbe = Memory.activeMemory
            print(
                "FIXTURE-LEAK   drop → \(Self.mb(afterDrop)), same-stream probe → \(Self.mb(afterSameStream)), MLX-thread-stream probe → \(Self.mb(afterProbe)), live segments: \(CompiledDecodeSegmentCache.liveSegmentDescription())"
            )
            return afterDrop
        }

        func run(_ label: String, cycles: Int, compiled: Bool, release: Bool) async throws {
            var previous = Memory.activeMemory
            var deltas: [Int] = []
            for _ in 1...cycles {
                let after = try await cycle(compiled: compiled, release: release)
                deltas.append(after - previous)
                previous = after
            }
            print("FIXTURE-LEAK \(label): growth per cycle \(deltas.map { Self.mb($0) }), total \(Self.mb(deltas.reduce(0, +)))")
        }

        // Control: bare compiled closures capturing weights, chained and re-called.
        var previous = Memory.activeMemory
        var deltas: [Int] = []
        for _ in 1...8 {
            MLXGPUExecutor.shared.sync {
                func once() {
                    let w1 = MLXArray.zeros([2048, 2048], dtype: .float32)
                    let w2 = MLXArray.zeros([2048, 2048], dtype: .float32)
                    let f1: ([MLXArray]) -> [MLXArray] = compile { a in [matmul(a[0], w1)] }
                    let f2: ([MLXArray]) -> [MLXArray] = compile { a in [matmul(a[0], w2) + a[0]] }
                    let x = MLXArray.zeros([8, 2048], dtype: .float32)
                    for _ in 0..<3 { eval(f2(f1([x]))) }
                }
                once()
            }
            Memory.clearCache()
            try? await Task.sleep(nanoseconds: 100_000_000)
            deltas.append(Memory.activeMemory - previous)
            previous = Memory.activeMemory
        }
        print("FIXTURE-LEAK bare chained compile: growth per cycle \(deltas.map { Self.mb($0) })")

        _ = try await cycle(compiled: true, release: true)  // warms kernels and libraries
        try await run("compiled + release", cycles: 10, compiled: true, release: true)
        try await run("compiled, dropped without release", cycles: 10, compiled: true, release: false)
        try await run("eager", cycles: 6, compiled: false, release: false)
    }
}
