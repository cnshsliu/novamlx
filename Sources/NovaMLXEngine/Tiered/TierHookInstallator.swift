import Foundation
import MLX
import MLXNN
import MLXLMCommon
import NovaMLXUtils

// Local typealias to avoid MLXNN import path ambiguity in installator body.
typealias TIEQuantizedLinear = QuantizedLinear

private extension String {
    /// Returns `self` minus `prefix` if it starts with `prefix`, else nil.
    func strippedPrefix(_ prefix: String) -> String? {
        guard hasPrefix(prefix) else { return nil }
        return String(dropFirst(prefix.count))
    }
}

// NovaMLX-TIE: TierHookInstallator
//
// One-shot installer that wires MLXNN's TierHooks.switchLinearHook and
// TierHooks.linearHook to forward calls into TierHookCoordinator. The hooks
// fire on every SwitchLinear/Linear callAsFunction from any model.
//
// Hot-path discipline: hooks must be cheap because they fire per-token per-layer.
// We deliberately do NOT call `indices.asArray()` synchronously (it forces
// GPU→CPU eval and would be O(num_layers) sync stalls per token). Instead
// we capture ObjectIdentifier (cheap) and defer materialization to Phase 3
// when the SSD streaming consumer actually needs the expert IDs.

public enum TierHookInstallator {
    private nonisolated(unsafe) static var installed = false

    /// NOVAMLX_TIE_TRACE=1: per-token breakdown of the per-expert hook
    /// (route readback sync / expert load / stack+eval / SSD ops).
    private nonisolated(unsafe) static let traceEnabled = ProcessInfo.processInfo.environment["NOVAMLX_TIE_TRACE"] == "1"
    private nonisolated(unsafe) static var trace = TierTrace()
    private nonisolated(unsafe) static var traceLastLayer = -1
    private struct TierTrace {
        var token = 0
        var indicesS: Double = 0
        var roundTripS: Double = 0
        var loadS: Double = 0
        var stackS: Double = 0
        var ssdOps = 0
        var layers = 0
        var missExperts = 0
    }
    private static func traceFlush() {
        let t = trace
        guard t.layers > 0 else { return }
        let line = String(
            format: "[TIE-TRACE] token %d layers %d: indices %.1f ms (round-trip %.1f ms), load %.1f ms (%d experts), stack %.1f ms, ssdOps %d",
            t.token, t.layers, t.indicesS * 1000, t.roundTripS * 1000, t.loadS * 1000, t.missExperts, t.stackS * 1000, t.ssdOps)
        NovaMLXLog.info(line)
        trace = TierTrace()
        trace.token = t.token + 1
    }
    private nonisolated(unsafe) static var installLock = NSLock()

    /// Toggle for Phase 3: when true, the SwitchLinear hook materializes
    /// indices and forwards expert IDs to the heat map. False (default) =
    /// record layer activity only, zero sync eval overhead.
    public nonisolated(unsafe) static var detailedExpertTracking = false

    public static func installIfNeeded() {
        installLock.lock(); defer { installLock.unlock() }
        guard !installed else { return }
        installed = true

        // Async hooks used to spawn a Task per Linear/SwitchLinear call
        // (hundreds per token). Heat-map + prefetch now run in the sync hook
        // from IDs we already materialized — no extra GPU sync, no Task.
        TierHooks.switchLinearHook = nil
        TierHooks.linearHook = nil
        // Sync hook: lazy weight load BEFORE matmul. First Linear in a layer
        // pays SSD; the rest hit WeightTierManager's layer-file cache.
        TierHooks.linearSyncHook = { instance in
            let id = ObjectIdentifier(instance)
            if TierContextStore.shared.isLoaded(id) {
                TierContextStore.shared.touch(id)
                if let ctx = TierContextStore.shared.get(id, kind: .linear) {
                    Self.prefetchAhead(ctx: ctx, expertIDs: [])
                }
                return
            }
            guard let ctx = TierContextStore.shared.get(id, kind: .linear) else { return }
            guard ctx.layerIdx >= 0 else { return }
            guard let linear = instance as? Linear else { return }
            ctx.policy.heatMap.record(layer: ctx.layerIdx, experts: [])
            do {
                let tensors = try ctx.policy.weightManager.readLayer(layer: ctx.layerIdx)
                func lookup(_ suffix: String) -> MLXArray? {
                    if let v = tensors[ctx.path + suffix] { return v }
                    if ctx.path.hasPrefix("layers."),
                       let v = tensors["model." + ctx.path + suffix] { return v }
                    if ctx.path.hasPrefix("model.layers."),
                       let stripped = ctx.path.strippedPrefix("model."),
                       let v = tensors[stripped + suffix] { return v }
                    return nil
                }
                if let weight = lookup(".weight") { linear.weight = weight }
                else { NovaMLXLog.warning("[TIE-SYNC] no weight key for path=\(ctx.path)") }
                if let bias = lookup(".bias") { linear.bias = bias }
                if let q = linear as? TIEQuantizedLinear {
                    if let scales = lookup(".scales") { q.scales = scales }
                    else { NovaMLXLog.warning("[TIE-SYNC] no scales key for path=\(ctx.path)") }
                    if let biases = lookup(".biases") { q.biases = biases }
                    NovaMLXLog.debug("[TIE-SYNC] QuantizedLinear loaded path=\(ctx.path)")
                }
                let shape = linear.weight.shape
                let bytes = Int64(shape.reduce(1, *) * linear.weight.dtype.size)
                TierContextStore.shared.markLoaded(
                    id, bytes: bytes, pinned: ctx.policy.weightManager.isLayerResident(ctx.layerIdx)
                ) { [weak linear] in
                    linear?.weight = MLXArray.zeros(shape)
                }
                Self.prefetchAhead(ctx: ctx, expertIDs: [])
            } catch {
                // SSD read failed — leave weight as-is (eager value).
            }
        }
        TierHooks.switchLinearSyncHook = { instance, indices in
            let id = ObjectIdentifier(instance)
            guard let ctx = TierContextStore.shared.get(id, kind: .switchLinear) else { return }
            guard ctx.layerIdx >= 0 else { return }
            guard let sw = instance as? SwitchLinear else { return }

            if ctx.policy.perExpertStreaming, !ctx.policy.weightManager.isLayerResident(ctx.layerIdx) {
                Self.applyPerExpertStreaming(id: id, ctx: ctx, sw: sw, indices: indices)
                return
            }

            if TierContextStore.shared.isLoaded(id) {
                TierContextStore.shared.touch(id)
                Self.prefetchAhead(ctx: ctx, expertIDs: [])
                return
            }
            do {
                // Whole table: dense models and resident MoE layers. Shard keys
                // may spell the module path differently (`layers.2.switch_mlp`
                // for `layers.2.mlp.switch_mlp`), so match by projection suffix.
                let tensors = try ctx.policy.weightManager.readLayerStacked(layer: ctx.layerIdx)
                let projection = ctx.path.split(separator: ".").last.map(String.init) ?? ""
                func find(_ suffix: String) -> MLXArray? {
                    if let v = tensors[ctx.path + suffix] { return v }
                    return tensors.first { $0.key.hasSuffix(".\(projection)\(suffix)") }?.value
                }
                if let weight = find(".weight") { sw.weight = weight }
                if let bias = find(".bias") { sw.bias = bias }
                if let q = sw as? QuantizedSwitchLinear {
                    if let scales = find(".scales") { q.scales = scales }
                    if let qBiases = find(".biases") { q.biases = qBiases }
                }
                let shape = sw.weight.shape
                let bytes = Int64(shape.reduce(1, *) * sw.weight.dtype.size)
                TierContextStore.shared.markLoaded(
                    id, bytes: bytes, pinned: ctx.policy.weightManager.isLayerResident(ctx.layerIdx)
                ) { [weak sw] in
                    sw?.weight = MLXArray.zeros(shape)
                }
                Self.prefetchAhead(ctx: ctx, expertIDs: [])
            } catch { }
        }
        NovaMLXLog.info("[TIE] global hooks installed (SwitchLinear + Linear)")
    }

    /// Per-expert MoE path. SwitchGLU hits this 3× with the same indices
    /// tensor — reuse the first asArray + remapping. Same expert set on
    /// the next token skips restack.
    private static func applyPerExpertStreaming(
        id: ObjectIdentifier,
        ctx: TierHookContext,
        sw: SwitchLinear,
        indices: MLXArray
    ) {
        let indicesId = ObjectIdentifier(indices)
        let cache = TierHotPathCache.shared

        var rawIndices: [Int]?
        var expertIDs: [Int]
        var localArray: MLXArray?

        if let hit = cache.reuseForward(layer: ctx.layerIdx, indicesId: indicesId) {
            expertIDs = hit.expertIDs
            localArray = hit.localIndices
        } else {
            let t0 = DispatchTime.now()
            let raw = materializeIndices(indices)
            if routeLogURL != nil && indices.size == 8 { logRoutes(layer: ctx.layerIdx, raw: raw) }
            if traceEnabled {
                trace.indicesS += elapsed(t0)
                // Second readback with nothing pending = pure round-trip cost;
                // the difference is what the GPU was still busy with.
                let t1 = DispatchTime.now()
                _ = materializeIndices(indices)
                trace.roundTripS += elapsed(t1)
            }
            if raw.isEmpty { return }
            rawIndices = raw
            expertIDs = Array(Set(raw)).sorted()
        }
        if expertIDs.isEmpty { return }
        if traceEnabled {
            if ctx.layerIdx < traceLastLayer { traceFlush() }
            traceLastLayer = ctx.layerIdx
            trace.layers += 1
        }

        ctx.policy.heatMap.record(layer: ctx.layerIdx, experts: expertIDs)

        if cache.stackedMatches(id: id, uniqueSorted: expertIDs) {
            let remapped: MLXArray
            if let local = localArray {
                remapped = local
            } else {
                let original = rawIndices ?? materializeIndices(indices)
                let globalToLocal = Dictionary(uniqueKeysWithValues: expertIDs.enumerated().map { ($1, $0) })
                remapped = MLXArray(original.map { globalToLocal[$0] ?? 0 })
                    .asType(.int32)
                    .reshaped(indices.shape)
                cache.rememberForward(
                    layer: ctx.layerIdx, indicesId: indicesId, indices: indices,
                    expertIDs: expertIDs, localIndices: remapped
                )
            }
            sw.tieLocalIndices = remapped
            Self.prefetchAhead(ctx: ctx, expertIDs: expertIDs)
            return
        }

        do {
            let tLoad = DispatchTime.now()
            let ssdBefore = traceEnabled ? ctx.policy.weightManager.ssdReadOps : 0
            let loaded = try ctx.policy.weightManager.loadActivatedExperts(
                layer: ctx.layerIdx, expertIDs: expertIDs)
            if traceEnabled {
                trace.loadS += elapsed(tLoad)
                trace.ssdOps += Int(ctx.policy.weightManager.ssdReadOps - ssdBefore)
                trace.missExperts += expertIDs.count
            }

            var weights: [MLXArray] = []
            var biasesList: [MLXArray] = []
            var hasBias = false
            var scalesList: [MLXArray] = []
            var qBiasesList: [MLXArray] = []
            var hasScales = false
            for e in expertIDs {
                guard let tensors = loaded[e] else { continue }
                func lookup(_ suffix: String) -> MLXArray? {
                    if let v = tensors[ctx.path + suffix] { return v }
                    if ctx.path.hasPrefix("layers."),
                       let v = tensors["model." + ctx.path + suffix] { return v }
                    if ctx.path.hasPrefix("model.layers."),
                       let stripped = ctx.path.strippedPrefix("model."),
                       let v = tensors[stripped + suffix] { return v }
                    if let last = ctx.path.split(separator: ".").last {
                        let tail = ".\(last)\(suffix)"
                        return tensors.first(where: { $0.key.hasSuffix(tail) })?.value
                    }
                    return nil
                }
                guard let w = lookup(".weight") else { continue }
                weights.append(w)
                if let b = lookup(".bias") {
                    biasesList.append(b)
                    hasBias = true
                }
                if let s = lookup(".scales") {
                    scalesList.append(s)
                    hasScales = true
                }
                if let qb = lookup(".biases") {
                    qBiasesList.append(qb)
                }
            }
            guard !weights.isEmpty else {
                NovaMLXLog.warning("[TIE-PE] no expert weights for path=\(ctx.path) layer=\(ctx.layerIdx) experts=\(expertIDs)")
                return
            }

            // Lazy: the stack is one small concat kernel that the step's next
            // sync evaluates anyway. Eager evals here cost one GPU round trip per
            // projection per layer (~30 ms/token on Ling) and bought nothing.
            let tStack = DispatchTime.now()
            sw.weight = MLX.stacked(weights, axis: 0)
            if hasBias && biasesList.count == weights.count {
                sw.bias = MLX.stacked(biasesList, axis: 0)
            }
            if let q = sw as? QuantizedSwitchLinear, hasScales {
                q.scales = MLX.stacked(scalesList, axis: 0)
                if !qBiasesList.isEmpty && qBiasesList.count == weights.count {
                    q.biases = MLX.stacked(qBiasesList, axis: 0)
                }
            }

            let remapped: MLXArray
            if let local = localArray {
                remapped = local
            } else {
                let original = rawIndices ?? materializeIndices(indices)
                let globalToLocal = Dictionary(uniqueKeysWithValues: expertIDs.enumerated().map { ($1, $0) })
                let localInts = original.map { globalToLocal[$0] ?? 0 }
                remapped = MLXArray(localInts).asType(.int32).reshaped(indices.shape)
            }
            sw.tieLocalIndices = remapped
            if traceEnabled { trace.stackS += elapsed(tStack) }
            cache.rememberForward(
                layer: ctx.layerIdx, indicesId: indicesId, indices: indices,
                expertIDs: expertIDs, localIndices: remapped
            )
            cache.rememberStacked(id: id, uniqueSorted: expertIDs)
            Self.prefetchAhead(ctx: ctx, expertIDs: expertIDs)
        } catch {
            NovaMLXLog.warning("[TIE-PE] per-expert load failed: \(error.localizedDescription)")
        }
    }

    /// Overlap next-layer I/O with this layer's GEMM. Same expert IDs are a
    /// cheap heuristic (MoE layers are correlated); heat-map top-k fills gaps.
    private static let prefetchDisabled = ProcessInfo.processInfo.environment["NOVAMLX_TIE_NOPREFETCH"] == "1"
    /// Set while a compiled piece is being traced: prefetch tasks would load
    /// shards on other threads during the trace.
    public nonisolated(unsafe) static var prefetchSuppressed = false

    private static func prefetchAhead(ctx: TierHookContext, expertIDs: [Int]) {
        guard !prefetchDisabled, !prefetchSuppressed else { return }
        let wm = ctx.policy.weightManager
        let current = ctx.layerIdx
        guard current >= 0 else { return }
        var next = current + 1
        let maxLayer = wm.maxLayerIndex
        if maxLayer >= 0 && next > maxLayer { next = 0 }
        wm.markHotLayers([current, next])

        if wm.isLayerResident(current) { return }
        if ctx.policy.perExpertStreaming || ctx.shardKind == .expert {
            var ids = expertIDs
            if ids.count > 16 {
                ids = Array(ids.prefix(16))
            }
            let hot = ctx.policy.heatMap.topExperts(layer: next, k: 8)
            if !hot.isEmpty {
                ids = Array(Set(ids + hot))
            }
            if !ids.isEmpty {
                wm.prefetchExperts(layer: next, expertIDs: ids)
            }
        } else {
            wm.prefetchLayer(next)
        }
    }

    private static func elapsed(_ t0: DispatchTime) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
    }

    /// NOVAMLX_TIE_ROUTES=<file>: append every layer's raw route list per token
    /// ("token layer id id ..."), for offline analysis of how predictable the
    /// routing is (window coverage for the predict-and-verify decode).
    private static let routeLogURL = ProcessInfo.processInfo.environment["NOVAMLX_TIE_ROUTES"].map {
        URL(fileURLWithPath: $0)
    }
    private static let routeLogLock = NSLock()
    private nonisolated(unsafe) static var routeLogToken = 0
    private nonisolated(unsafe) static var routeLogLastLayer = -1
    private nonisolated(unsafe) static var routeLogHandle: FileHandle?

    private static func logRoutes(layer: Int, raw: [Int]) {
        guard let url = routeLogURL else { return }
        routeLogLock.lock(); defer { routeLogLock.unlock() }
        if routeLogHandle == nil {
            if FileManager.default.fileExists(atPath: url.path) {
                try? FileManager.default.removeItem(at: url)
            }
            FileManager.default.createFile(atPath: url.path, contents: nil)
            routeLogHandle = try? FileHandle(forWritingTo: url)
        }
        if layer < routeLogLastLayer { routeLogToken += 1 }
        routeLogLastLayer = layer
        let line = "\(routeLogToken) \(layer) " + raw.map(String.init).joined(separator: " ") + "\n"
        routeLogHandle?.write(Data(line.utf8))
    }

    private static func materializeIndices(_ indices: MLXArray) -> [Int] {
        if indices.dtype == .int64 {
            return indices.asArray(Int.self)
        }
        return indices.asArray(Int32.self).map { Int($0) }
    }
}
