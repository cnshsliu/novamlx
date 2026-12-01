import Foundation
import MLX
import Testing

/// Mirror of /tmp/ling32/sync_probe2.py: 42 Ling-shaped pieces (4 dense
/// matmuls + a 32 MB stack + 3 expert batched matmuls), with or without a
/// readback after each. Python/MLX 0.32.5 runs both in ~21 ms; this tells
/// whether mlx-swift pays extra per eval. Run with NOVA_MLX_SYNC_PROBE=1.
@Suite("MLX sync probe", .serialized)
struct MLXSyncProbeTests {
    @Test("Per-readback cost of Ling-shaped pieces")
    func probe() {
        guard ProcessInfo.processInfo.environment["NOVA_MLX_SYNC_PROBE"] == "1" else { return }
        let w1 = MLXRandom.normal([8, 2560, 768]).asType(.bfloat16)
        let w2 = MLXRandom.normal([8, 768, 2560]).asType(.bfloat16)
        let w3 = MLXRandom.normal([8, 2560, 768]).asType(.bfloat16)
        let kda = (0..<4).map { _ in MLXRandom.normal([2560, 2560]).asType(.bfloat16) }
        let x0 = MLXRandom.normal([1, 2560]).asType(.bfloat16)
        MLX.eval(w1, w2, w3, x0)
        MLX.eval(kda)

        func piece(_ i: Int) -> (MLXArray, MLXArray) {
            var x = x0
            for k in kda { x = x + matmul(x, k) * 0.01 }
            let s = MLX.stacked((0..<8).map { w1[$0 % 8] }, axis: 0)
            var h = matmul(x, s)                                   // [8, 1, 768]
            h = matmul(h, w2).sum(axis: 0)                         // [1, 2560]
            h = matmul(broadcast(h, to: [8, 1, 2560]), w3).sum(axis: 0)
            return (h.sum(), MLXArray([Int32](repeating: Int32(i), count: 8)))
        }

        func run(sync: Bool) -> (Double, [Double]) {
            var outs: [MLXArray] = []
            var per: [Double] = []
            let t0 = DispatchTime.now()
            for i in 0..<42 {
                let t1 = DispatchTime.now()
                let (z, idx) = piece(i)
                outs.append(z)
                if sync {
                    _ = idx.asArray(Int32.self)
                    per.append(Double(DispatchTime.now().uptimeNanoseconds - t1.uptimeNanoseconds) / 1e6)
                }
            }
            MLX.eval(outs)
            return (Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6, per)
        }
        _ = run(sync: true)
        _ = run(sync: false)
        for sync in [false, true] {
            var totals: [Double] = []
            var per: [Double] = []
            for _ in 0..<6 {
                let (t, p) = run(sync: sync)
                totals.append(t)
                per.append(contentsOf: p)
            }
            totals.sort()
            per.sort()
            print(String(format: "MLX-PROBE sync=%d: median total %.1f ms per 42 pieces; per-piece median %.2f ms, p90 %.2f ms",
                         sync ? 1 : 0, totals[totals.count / 2], per.isEmpty ? 0 : per[per.count / 2], per.isEmpty ? 0 : per[Int(Double(per.count) * 0.9)]))
        }
    }
}
