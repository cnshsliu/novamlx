import Foundation
import MLX
import MLXLMCommon
import NovaMLXUtils

/// The routed experts of one MoE layer, stacked in the order of `expertIDs`
/// (`[k, out, in]` per projection), with the route list remapped to that order.
///
/// Built by ``TierExpertResolver`` from the per-expert cache / shards. The
/// compiled TIE decode passes these arrays into a compiled function as
/// arguments, so a trace never captures a stale stack; the eager hook path
/// assigns them to the SwitchLinear instead.
public struct TierExpertWeights {
    public let gateWeight: MLXArray
    public let gateScales: MLXArray?
    public let gateBiases: MLXArray?
    public let upWeight: MLXArray
    public let upScales: MLXArray?
    public let upBiases: MLXArray?
    public let downWeight: MLXArray
    public let downScales: MLXArray?
    public let downBiases: MLXArray?
    /// int32, same shape as the router's indices; values are row numbers into the stacks.
    public let localIndices: MLXArray

    /// Flat `[gate w, s, b, up w, s, b, down w, s, b, local]`; nil scales/biases become empty arrays.
    public var arrays: [MLXArray] {
        let empty = MLXArray()
        return [
            gateWeight, gateScales ?? empty, gateBiases ?? empty,
            upWeight, upScales ?? empty, upBiases ?? empty,
            downWeight, downScales ?? empty, downBiases ?? empty,
            localIndices,
        ]
    }

    public init(arrays: [MLXArray]) {
        precondition(arrays.count == 10, "TierExpertWeights needs 10 arrays")
        func optional(_ a: MLXArray) -> MLXArray? { a.size == 0 ? nil : a }
        gateWeight = arrays[0]
        gateScales = optional(arrays[1])
        gateBiases = optional(arrays[2])
        upWeight = arrays[3]
        upScales = optional(arrays[4])
        upBiases = optional(arrays[5])
        downWeight = arrays[6]
        downScales = optional(arrays[7])
        downBiases = optional(arrays[8])
        localIndices = arrays[9]
    }

    init(
        gate: ([MLXArray], [MLXArray], [MLXArray]),
        up: ([MLXArray], [MLXArray], [MLXArray]),
        down: ([MLXArray], [MLXArray], [MLXArray]),
        localIndices: MLXArray
    ) {
        func stack(_ arrays: [MLXArray]) -> MLXArray {
            arrays.isEmpty ? MLXArray() : MLX.stacked(arrays, axis: 0)
        }
        self.init(arrays: [
            stack(gate.0), stack(gate.1), stack(gate.2),
            stack(up.0), stack(up.1), stack(up.2),
            stack(down.0), stack(down.1), stack(down.2),
            localIndices,
        ])
    }
}

/// Turns a layer's raw route list into stacked expert weights.
///
/// Shared by the eager SwitchLinear hook (prefill, uncompiled fallback) and the
/// TIE-aware compiled decode (one call per MoE layer per token). CPU only: the
/// shard tensors come from the per-expert cache (hits) or parallel file reads
/// (misses); the stacks and the index remap stay lazy so the step's next sync
/// evaluates them with the rest of the layer.
public enum TierExpertResolver {
    /// Contexts of a layer's three expert projections, from the hook registry.
    public struct Projections {
        public let gate: TierHookContext
        public let up: TierHookContext
        public let down: TierHookContext

        /// nil unless all three projections are registered under per-expert streaming.
        public init?(gate: SwitchLinear, up: SwitchLinear, down: SwitchLinear) {
            guard
                let g = TierContextStore.shared.get(ObjectIdentifier(gate), kind: .switchLinear),
                let u = TierContextStore.shared.get(ObjectIdentifier(up), kind: .switchLinear),
                let d = TierContextStore.shared.get(ObjectIdentifier(down), kind: .switchLinear),
                g.policy.perExpertStreaming, g.layerIdx >= 0,
                u.layerIdx == g.layerIdx, d.layerIdx == g.layerIdx
            else { return nil }
            self.gate = g
            self.up = u
            self.down = d
        }

        public var layer: Int { gate.layerIdx }
    }

    /// Resolve `rawIndices` (the router's expert ids, any order) for one layer.
    /// `indicesShape` is the shape to give `localIndices` (the router tensor's).
    public static func resolve(
        _ projections: Projections, rawIndices: [Int], indicesShape: [Int]
    ) throws -> TierExpertWeights {
        let layer = projections.layer
        let expertIDs = Array(Set(rawIndices)).sorted()
        guard !expertIDs.isEmpty else { throw TierError.notBound }
        let wm = projections.gate.policy.weightManager
        projections.gate.policy.heatMap.record(layer: layer, experts: expertIDs)
        let loaded = try wm.loadActivatedExperts(layer: layer, expertIDs: expertIDs)

        func stack(_ ctx: TierHookContext, _ suffix: String) -> [MLXArray] {
            var out: [MLXArray] = []
            out.reserveCapacity(expertIDs.count)
            for e in expertIDs {
                if let t = lookup(loaded[e], ctx: ctx, suffix: suffix) { out.append(t) }
            }
            return out
        }
        func triple(_ ctx: TierHookContext) -> ([MLXArray], [MLXArray], [MLXArray]) {
            (stack(ctx, ".weight"), stack(ctx, ".scales"), stack(ctx, ".biases"))
        }
        let g = triple(projections.gate)
        let u = triple(projections.up)
        let d = triple(projections.down)
        guard g.0.count == expertIDs.count, u.0.count == expertIDs.count,
            d.0.count == expertIDs.count
        else {
            NovaMLXLog.warning("[TIE-PE] layer \(layer): incomplete expert tensors for \(expertIDs)")
            throw TierError.notBound
        }
        // Scales / quantization biases: every projection of a quantized layer has them.
        let quantized = g.1.count == expertIDs.count && u.1.count == expertIDs.count
            && d.1.count == expertIDs.count
        let hasQBiases = quantized && g.2.count == expertIDs.count
            && u.2.count == expertIDs.count && d.2.count == expertIDs.count
        let globalToLocal = Dictionary(uniqueKeysWithValues: expertIDs.enumerated().map { ($1, $0) })
        let local = MLXArray(rawIndices.map { globalToLocal[$0] ?? 0 }).asType(.int32)
            .reshaped(indicesShape)
        return TierExpertWeights(
            gate: (g.0, quantized ? g.1 : [], hasQBiases ? g.2 : []),
            up: (u.0, quantized ? u.1 : [], hasQBiases ? u.2 : []),
            down: (d.0, quantized ? d.1 : [], hasQBiases ? d.2 : []),
            localIndices: local)
    }

    /// Find a projection's tensor in an expert's shard by its registered path.
    static func lookup(_ tensors: [String: MLXArray]?, ctx: TierHookContext, suffix: String) -> MLXArray? {
        guard let tensors else { return nil }
        if let v = tensors[ctx.path + suffix] { return v }
        if ctx.path.hasPrefix("layers."), let v = tensors["model." + ctx.path + suffix] { return v }
        if ctx.path.hasPrefix("model.layers."),
            let v = tensors[String(ctx.path.dropFirst(6)) + suffix]
        {
            return v
        }
        if let last = ctx.path.split(separator: ".").last {
            let tail = ".\(last)\(suffix)"
            return tensors.first(where: { $0.key.hasSuffix(tail) })?.value
        }
        return nil
    }
}
