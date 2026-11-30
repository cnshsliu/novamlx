import Foundation
import IOKit
import MLX
import MLXFast

// KDA (Kimi delta attention) prefill kernels for Ling 3.x, ported from oMLX
// (omlx/patches/glm53_kda_recurrence.py and glm53_kda_prework.py, Apache-2.0,
// Copyright the oMLX authors).
//
// The vector-gated delta rule, per token and head, with a per-channel forget gate:
//
//     S = S * g                 (decay, broadcast over value rows)
//     p = S . k
//     S = S + k * (v - p) * beta
//     y = S . q
//
// The stock prefill materializes the fp32 gate as a [T, H, 128] tensor and runs
// one simdgroup per value row; these kernels evaluate the gate while staging
// (exp(lb * sigmoid(exp(A_log) * (a + dt_bias))), the same expression as the
// stock safe gate), keep the fp32 state in registers and split the value rows
// over the GPU so the sequential recurrence runs once per prompt in one launch.
// The prework (short conv + SiLU + L2(q/k) + q scale + conv-state roll) and the
// norm-gate epilogue (RMSNorm + weight + sigmoid gate) are fused into one
// dispatch each; they were a chain of elementwise ops over every prompt row.
//
// Two recurrence variants, both exact for the stock math up to the fp32
// summation order of the two dots (the same order in both):
// * blocked: 64 value rows per threadgroup, two rows per 8 lanes, 16-token
//   blocks, register prefetch of the next block. The one to use on non-NAX
//   GPUs (oMLX measured per-core ~1.5x slower than blocked on an M3 Ultra).
// * per-core: the H*128 value rows split into one contiguous range per GPU
//   core, one threadgroup per core, 12-token unrolled blocks with a
//   reduce-scatter of four steps' q.S partials. oMLX's default on NAX GPUs.
//
// NOVAMLX_BAILINGV3_KDA_RECURRENCE=blocked|percore selects the fused path,
// stock (the default) keeps the unfused one. On Ling-3.2-air on an M4 Max the
// fused path is correct (parity test below) but gains little: 2-10% on a KDA
// layer at 2048-8192 tokens, 0-5% on the whole prefill, because the layer is
// dominated by its six quantized projections.

enum BailingV3KDAKernels {
    static let header = "#include <metal_stdlib>\nusing namespace metal;"

    // MARK: - Blocked recurrence

    struct BlockedConfig {
        var tb = 16  // tokens staged per threadgroup block
        var db = 64  // value rows per threadgroup
        var rows = 2  // value rows per thread (1 or 2)
        var prefetch = true
        var threads: Int { db / rows * 8 }
    }

    private static let gateExpr = """
        {
                        const float x = decay * (static_cast<float>(SRC) + dtb[d]);
                        const float e = 1 / (1 + metal::precise::exp(metal::abs(x)));
                        const float sig = (x < 0) ? e : 1 - e;
                        g_s[r][d] = metal::precise::exp(lb * sig);
                    }

        """

    /// Sum part[rows] over the 8 lanes of a row group into P[rows] on every lane.
    private static func reduceAll(rows: Int) -> String {
        if rows == 1 {
            return """
                        float P[1] = {part[0]};
                        P[0] += simd_shuffle_xor(P[0], 4);
                        P[0] += simd_shuffle_xor(P[0], 2);
                        P[0] += simd_shuffle_xor(P[0], 1);

            """
        }
        // Reduce-scatter (each half of the lanes finishes one row), then swap.
        return """
                    const bool h2 = (seg & 4) != 0;
                    float keep = h2 ? part[1] : part[0];
                    keep += simd_shuffle_xor(h2 ? part[0] : part[1], 4);
                    keep += simd_shuffle_xor(keep, 2);
                    keep += simd_shuffle_xor(keep, 1);
                    const float other = simd_shuffle_xor(keep, 4);
                    float P[2] = {h2 ? other : keep, h2 ? keep : other};

        """
    }

    /// Sum part[rows] over the row lanes; `writer` lanes hold row `own` in `keep`.
    private static func reduceOne(rows: Int) -> String {
        if rows == 1 {
            return """
                        float keep = part[0];
                        keep += simd_shuffle_down(keep, 4);
                        keep += simd_shuffle_down(keep, 2);
                        keep += simd_shuffle_down(keep, 1);
                        const int own = 0;
                        const bool writer = seg == 0;

            """
        }
        return """
                    const bool h2 = (seg & 4) != 0;
                    float keep = h2 ? part[1] : part[0];
                    keep += simd_shuffle_xor(h2 ? part[0] : part[1], 4);
                    keep += simd_shuffle_xor(keep, 2);
                    keep += simd_shuffle_xor(keep, 1);
                    const int own = h2 ? 1 : 0;
                    const bool writer = (seg & 3) == 0;

        """
    }

    static func blockedSource(_ cfg: BlockedConfig) -> String {
        let tb = cfg.tb, db = cfg.db, r = cfg.rows, nt = cfg.threads
        let prologue: String
        let staging: String
        let afterBarrier: String
        if cfg.prefetch {
            prologue = """
                constexpr int NQK = (TB * Dk + NT - 1) / NT;
                    constexpr int NV = (TB * DB + NT - 1) / NT;
                    InT pk[NQK];
                    InT pq[NQK];
                    InT pa[NQK];
                    InT pv[NV];
                    InT pb = InT(0);
                #define KDA_FETCH(T0N) { \\
                        const int ttn = min(TB, T - (T0N)); \\
                        for (int j = 0; j < NQK; ++j) { \\
                            const int p = tid + j * NT; \\
                            if (p < ttn * Dk) { \\
                                const int r = p / Dk, d = p % Dk; \\
                                const size_t off = (size_t)((T0N) + r) * qk_row + d; \\
                                pk[j] = k_base[off]; \\
                                pq[j] = q_base[off]; \\
                                pa[j] = a_base[off]; \\
                            } \\
                        } \\
                        for (int j = 0; j < NV; ++j) { \\
                            const int p = tid + j * NT; \\
                            if (p < ttn * DB) { \\
                                pv[j] = v_base[(size_t)((T0N) + p / DB) * v_row + p % DB]; \\
                            } \\
                        } \\
                        if (tid < ttn) pb = beta_base[(size_t)((T0N) + tid) * H]; \\
                    }
                    KDA_FETCH(0)

            """
            staging = """
                        for (int j = 0; j < NQK; ++j) {
                            const int p = tid + j * NT;
                            if (p < tt * Dk) {
                                const int r = p / Dk, d = p % Dk;
                                k_s[r][d] = pk[j];
                                q_s[r][d] = pq[j];
                \(gateExpr.replacingOccurrences(of: "SRC", with: "pa[j]"))            }
                        }
                        for (int j = 0; j < NV; ++j) {
                            const int p = tid + j * NT;
                            if (p < tt * DB) {
                                v_s[p / DB][p % DB] = pv[j];
                            }
                        }
                        if (tid < tt) b_s[tid] = static_cast<float>(pb);

            """
            afterBarrier = "        if (t0 + TB < T) KDA_FETCH(t0 + TB)\n"
        } else {
            prologue = ""
            staging = """
                        for (int p = tid; p < tt * Dk; p += NT) {
                            const int r = p / Dk, d = p % Dk;
                            const size_t off = (size_t)(t0 + r) * qk_row + d;
                            k_s[r][d] = k_base[off];
                            q_s[r][d] = q_base[off];
                \(gateExpr.replacingOccurrences(of: "SRC", with: "a_base[off]"))        }
                        for (int p = tid; p < tt * DB; p += NT) {
                            v_s[p / DB][p % DB] = v_base[(size_t)(t0 + p / DB) * v_row + p % DB];
                        }
                        for (int p = tid; p < tt; p += NT) {
                            b_s[p] = static_cast<float>(beta_base[(size_t)(t0 + p) * H]);
                        }

            """
            afterBarrier = ""
        }
        return """
            constexpr int TB = \(tb);
                constexpr int DB = \(db);
                constexpr int R = \(r);
                constexpr int NT = \(nt);
                const int tid = thread_position_in_threadgroup.x;
                const int blk = threadgroup_position_in_grid.x;
                const int h = threadgroup_position_in_grid.y;
                const int b = threadgroup_position_in_grid.z;
                const int dv0 = blk * DB;
                // thread -> (group of R value rows, 16-channel segment); the 8 segment
                // lanes of a row group are adjacent in one simdgroup.
                const int rg = tid / 8;
                const int seg = tid % 8;
                const int d0 = seg * 16;
                threadgroup InT k_s[TB][Dk + 8];
                threadgroup InT q_s[TB][Dk + 8];
                threadgroup InT v_s[TB][DB + 8];
                threadgroup float b_s[TB];
                threadgroup float g_s[TB][Dk + 4];

                const size_t qk_row = (size_t)H * Dk;
                const size_t v_row = (size_t)H * Dv;
                const device InT* k_base = k + ((size_t)b * T * H + h) * Dk;
                const device InT* q_base = q + ((size_t)b * T * H + h) * Dk;
                const device InT* a_base = a + ((size_t)b * T * H + h) * Dk;
                const device InT* v_base = v + ((size_t)b * T * H + h) * Dv + dv0;
                auto beta_base = beta + (size_t)b * T * H + h;
                const device float* dtb = dt_bias + (size_t)h * Dk;
                const float decay = metal::precise::exp(A_log[h]);
                const float lb = lower_bound;

                float4 st[R][4];
                for (int r = 0; r < R; ++r) {
                    const device float4* S_in = (const device float4*)(
                        state_in + (((size_t)b * H + h) * Dv + dv0 + rg * R + r) * Dk + d0);
                    for (int i = 0; i < 4; ++i) st[r][i] = S_in[i];
                }
                device InT* y_base = y + ((size_t)b * T * H + h) * Dv + dv0 + rg * R;\(prologue)
                for (int t0 = 0; t0 < T; t0 += TB) {
                    const int tt = min(TB, T - t0);\(staging)        threadgroup_barrier(mem_flags::mem_threadgroup);
            \(afterBarrier)        for (int t = 0; t < tt; ++t) {
                        const threadgroup float4* g4 = (const threadgroup float4*)&g_s[t][d0];
                        const float bt = b_s[t];
                        const threadgroup vec<InT, 4>* k4 = (const threadgroup vec<InT, 4>*)&k_s[t][d0];
                        const threadgroup vec<InT, 4>* q4 = (const threadgroup vec<InT, 4>*)&q_s[t][d0];
                        float4 kf[4];
                        for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
                        float part[R];
                        // decay the state rows in place, then k.S
                        for (int r = 0; r < R; ++r) {
                            float4 p4 = 0.0f;
                            for (int i = 0; i < 4; ++i) {
                                st[r][i] = st[r][i] * g4[i];
                                p4 += st[r][i] * kf[i];
                            }
                            part[r] = (p4.x + p4.y) + (p4.z + p4.w);
                        }
                        {\(reduceAll(rows: r))            // delta rule update, then q.S
                            for (int r = 0; r < R; ++r) {
                                const float delta =
                                    (static_cast<float>(v_s[t][rg * R + r]) - P[r]) * bt;
                                float4 o4 = 0.0f;
                                for (int i = 0; i < 4; ++i) {
                                    st[r][i] = st[r][i] + kf[i] * delta;
                                    o4 += st[r][i] * float4(q4[i]);
                                }
                                part[r] = (o4.x + o4.y) + (o4.z + o4.w);
                            }
                        }
                        {\(reduceOne(rows: r))            if (writer) {
                                y_base[(size_t)(t0 + t) * v_row + own] = static_cast<InT>(keep);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                for (int r = 0; r < R; ++r) {
                    device float4* S_out = (device float4*)(
                        state_out + (((size_t)b * H + h) * Dv + dv0 + rg * R + r) * Dk + d0);
                    for (int i = 0; i < 4; ++i) S_out[i] = st[r][i];
                }

            """
    }

    // MARK: - Per-core recurrence

    private static let pcTB = 12  // tokens per staged block (full blocks are unrolled)
    private static let pcMaxRows = 128  // rows per threadgroup: 8 lanes each, at most 2 heads

    private static func pcGate(src: String, d: String, s: String, dst: String) -> String {
        """
        {
                        const float x = decay[\(s)] * (static_cast<float>(\(src)) + dtb[\(s)][\(d)]);
                        const float e = 1 / (1 + metal::precise::exp(metal::abs(x)));
                        const float sig = (x < 0) ? e : 1 - e;
                        \(dst) = metal::precise::exp(lb * sig);
                    }
        """
    }

    /// q.S partial of one step -> y on lane 0 (tree 4, 2, 1).
    private static func pcReduceY(_ t: String) -> String {
        """
                {
                        float yv = o;
                        yv += simd_shuffle_xor(yv, 4);
                        yv += simd_shuffle_xor(yv, 2);
                        yv += simd_shuffle_xor(yv, 1);
                        if (ln == 0 && active) y_row[(size_t)(t0 + \(t)) * v_row] = static_cast<InT>(yv);
                    }
        """
    }

    /// q.S partials of steps s0..s0+3 (yq0..yq3) -> a reduce-scatter over the
    /// 8 lanes with the tree of pcReduceY (lane ^4, ^2, ^1), leaving step
    /// s0 + 2*b2 + b1 on the lanes (b2, b1, 0): bit-identical to per-step sums.
    private static func pcReduceY4(_ s0: Int) -> String {
        """
                {
                        const float ya = (qb2 ? yq2 : yq0) + simd_shuffle_xor(qb2 ? yq0 : yq2, 4);
                        const float yb = (qb2 ? yq3 : yq1) + simd_shuffle_xor(qb2 ? yq1 : yq3, 4);
                        float yv = (qb1 ? yb : ya) + simd_shuffle_xor(qb1 ? ya : yb, 2);
                        yv += simd_shuffle_xor(yv, 1);
                        if ((ln & 1) == 0 && active)
                            y_row[(size_t)(t0 + \(s0) + ysel) * v_row] = static_cast<InT>(yv);
                    }
        """
    }

    /// One recurrence step at block-local index `t` (an int, or "t" in the tail loop).
    /// `reduce4Prev`: reduce the four pending q.S partials of steps
    /// reduce4Prev..+3 after this step's decay and k.S FMAs. `keep`: store this
    /// step's partial in yq<keep> (nil: reduce it right away).
    private static func pcStep(_ t: String, reduce4Prev: Int?, keep: Int?) -> String {
        var code = """
            { // step \(t)
                    const threadgroup float4* g4 = (const threadgroup float4*)&g_s[slot][\(t)][d0];
                    const threadgroup vec<InT, 4>* k4 = (const threadgroup vec<InT, 4>*)&k_s[slot][\(t)][d0];
                    const threadgroup vec<InT, 4>* q4 = (const threadgroup vec<InT, 4>*)&q_s[slot][\(t)][d0];
                    const float bt = b_s[slot][\(t)];
                    const float vt = static_cast<float>(v_s[\(t)][rg]);
                    float4 kf[4];
                    for (int i = 0; i < 4; ++i) kf[i] = float4(k4[i]);
                    // decay the state row in place, then k.S
                    float4 p4 = 0.0f;
                    for (int i = 0; i < 4; ++i) {
                        st[i] = st[i] * g4[i];
                        p4 += st[i] * kf[i];
                    }
                    float p = (p4.x + p4.y) + (p4.z + p4.w);

            """
        if let reduce4Prev {
            code += pcReduceY4(reduce4Prev)
        }
        code += """
                        p += simd_shuffle_xor(p, 4);
                        p += simd_shuffle_xor(p, 2);
                        p += simd_shuffle_xor(p, 1);
                        // delta rule update, then q.S
                        const float delta = (vt - p) * bt;
                        float4 o4 = 0.0f;
                        for (int i = 0; i < 4; ++i) {
                            st[i] = st[i] + kf[i] * delta;
                            o4 += st[i] * float4(q4[i]);
                        }
                        const float o = (o4.x + o4.y) + (o4.z + o4.w);

            """
        if let keep {
            code += "\n            yq\(keep) = o;\n"
        } else {
            code += pcReduceY(t)
        }
        return code + "\n        }\n"
    }

    static func perCoreSource(tb: Int, maxRows: Int) -> String {
        let n4 = tb / 4 * 4
        var full = ""
        for t in 0..<tb {
            if t < n4 {
                full += pcStep("\(t)", reduce4Prev: (t % 4 == 0 && t > 0) ? t - 4 : nil, keep: t % 4)
            } else {
                if t == n4 && n4 > 0 {
                    full += pcReduceY4(n4 - 4)
                }
                full += pcStep("\(t)", reduce4Prev: nil, keep: nil)
            }
        }
        if n4 == tb {
            full += pcReduceY4(tb - 4)
        }
        let tail = "for (int t = 0; t < tt; ++t) " + pcStep("t", reduce4Prev: nil, keep: nil)
        let gates = """

                    for (int j = 0; j < NQK; ++j) {
                        const int p = tid + j * NT;
                        const int s = min(p / (TB * (Dk / 4)), 1);
                        const int c4 = (p % (TB * (Dk / 4))) % (Dk / 4);
                        for (int c = 0; c < 4; ++c) \(pcGate(src: "pa[j][c]", d: "4 * c4 + c", s: "s", dst: "gv[j][c]"))
                    }

            """
        return """
            constexpr int TB = \(tb);
                constexpr int MR = \(maxRows);
                constexpr int NT = MR * 8;
                constexpr int TOTAL = H * Dv;
                const int tid = thread_position_in_threadgroup.x;
                const int tg = threadgroup_position_in_grid.x;
                const int b = threadgroup_position_in_grid.z;
                // even-aligned row range [r0, r1) of the flattened (head, value row) axis
                const int r0 = 2 * ((tg * (TOTAL / 2)) / NTG);
                const int r1 = 2 * (((tg + 1) * (TOTAL / 2)) / NTG);
                const int nrows = r1 - r0;
                const int hA = r0 / Dv;
                const int nh = (r1 - 1) / Dv - hA + 1;  // heads covered: 1 or 2
                const int rg = tid / 8;  // value row within the range
                const int ln = tid % 8;  // 16-channel segment
                const int d0 = ln * 16;
                const bool active = r0 + rg < r1;
                const int slot = active ? ((r0 + rg) / Dv - hA) : 0;
                const bool qb2 = (ln & 4) != 0, qb1 = (ln & 2) != 0;
                const int ysel = (qb2 ? 2 : 0) + (qb1 ? 1 : 0);

                threadgroup InT k_s[2][TB][Dk + 8];
                threadgroup InT q_s[2][TB][Dk + 8];
                threadgroup float g_s[2][TB][Dk + 4];
                threadgroup InT v_s[TB][MR];
                threadgroup float b_s[2][TB];

                const size_t qk_row = (size_t)H * Dk;
                const size_t v_row = (size_t)H * Dv;
                const device InT* k_base = k + ((size_t)b * T * H + hA) * Dk;
                const device InT* q_base = q + ((size_t)b * T * H + hA) * Dk;
                const device InT* a_base = a + ((size_t)b * T * H + hA) * Dk;
                const device InT* v_base = v + (size_t)b * T * H * Dv + r0;
                auto beta_base = beta + (size_t)b * T * H + hA;
                device InT* y_row = y + (size_t)b * T * H * Dv + r0 + rg;
                const int hB = min(hA + 1, H - 1);
                const device float* dtb[2] = {dt_bias + (size_t)hA * Dk, dt_bias + (size_t)hB * Dk};
                const float decay[2] = {metal::precise::exp(A_log[hA]), metal::precise::exp(A_log[hB])};
                const float lb = lower_bound;

                float4 st[4];
                {
                    const device float4* S_in = (const device float4*)(
                        state_in + ((size_t)b * H * Dv + (active ? r0 + rg : r0)) * Dk + d0);
                    for (int i = 0; i < 4; ++i) st[i] = S_in[i];
                }

                // register prefetch of one block for both head slots
                constexpr int NQK = (2 * TB * (Dk / 4) + NT - 1) / NT;
                constexpr int NV = (TB * (MR / 2) + NT - 1) / NT;
                vec<InT, 4> pk[NQK], pq[NQK], pa[NQK];
                float4 gv[NQK];
                for (int j = 0; j < NQK; ++j) {
                    pk[j] = vec<InT, 4>(0);
                    pq[j] = vec<InT, 4>(0);
                    pa[j] = vec<InT, 4>(0);
                }
                vec<InT, 2> pv[NV];
                InT pb = InT(0);
            #define KDA_FETCH(T0N) { \\
                    const int ttn = min(TB, T - (T0N)); \\
                    for (int j = 0; j < NQK; ++j) { \\
                        const int p = tid + j * NT; \\
                        const int s = p / (TB * (Dk / 4)), rem = p % (TB * (Dk / 4)); \\
                        const int r = rem / (Dk / 4), c4 = rem % (Dk / 4); \\
                        if (s < nh && r < ttn) { \\
                            const size_t off = (size_t)((T0N) + r) * qk_row + (size_t)s * Dk + 4 * c4; \\
                            pk[j] = *(const device vec<InT, 4>*)(k_base + off); \\
                            pq[j] = *(const device vec<InT, 4>*)(q_base + off); \\
                            pa[j] = *(const device vec<InT, 4>*)(a_base + off); \\
                        } \\
                    } \\
                    for (int j = 0; j < NV; ++j) { \\
                        const int p = tid + j * NT; \\
                        const int r = p / (nrows / 2), c2 = p % (nrows / 2); \\
                        if (r < ttn) \\
                            pv[j] = *(const device vec<InT, 2>*)(v_base + (size_t)((T0N) + r) * v_row + 2 * c2); \\
                    } \\
                    if (tid < nh * TB && tid % TB < ttn) \\
                        pb = beta_base[(size_t)((T0N) + tid % TB) * H + tid / TB]; \\
                }
            #define KDA_STAGE(TTN) { \\
                    for (int j = 0; j < NQK; ++j) { \\
                        const int p = tid + j * NT; \\
                        const int s = p / (TB * (Dk / 4)), rem = p % (TB * (Dk / 4)); \\
                        const int r = rem / (Dk / 4), c4 = rem % (Dk / 4); \\
                        if (s < nh && r < (TTN)) { \\
                            *(threadgroup vec<InT, 4>*)(&k_s[s][r][4 * c4]) = pk[j]; \\
                            *(threadgroup vec<InT, 4>*)(&q_s[s][r][4 * c4]) = pq[j]; \\
                            *(threadgroup float4*)(&g_s[s][r][4 * c4]) = gv[j]; \\
                        } \\
                    } \\
                    for (int j = 0; j < NV; ++j) { \\
                        const int p = tid + j * NT; \\
                        const int r = p / (nrows / 2), c2 = p % (nrows / 2); \\
                        if (r < (TTN)) *(threadgroup vec<InT, 2>*)(&v_s[r][2 * c2]) = pv[j]; \\
                    } \\
                    if (tid < nh * TB && tid % TB < (TTN)) b_s[tid / TB][tid % TB] = static_cast<float>(pb); \\
                }

                KDA_FETCH(0)
            \(gates)    KDA_STAGE(min(TB, T))
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float yq0 = 0.0f, yq1 = 0.0f, yq2 = 0.0f, yq3 = 0.0f;
                for (int t0 = 0; t0 < T; t0 += TB) {
                    const int tt = min(TB, T - t0);
                    const bool more = t0 + TB < T;
                    if (more) KDA_FETCH(t0 + TB)
                    if (active) {
                        if (tt == TB) {
            \(full)        } else {
            \(tail)        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (more) {
            \(gates)        KDA_STAGE(min(TB, T - t0 - TB))
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            #undef KDA_FETCH
            #undef KDA_STAGE

                if (active) {
                    device float4* S_out = (device float4*)(
                        state_out + ((size_t)b * H * Dv + r0 + rg) * Dk + d0);
                    for (int i = 0; i < 4; ++i) S_out[i] = st[i];
                }

            """
    }

    // MARK: - Prework and norm-gate

    static let preworkSource = """
            uint lane = thread_position_in_threadgroup.x;
                uint row = threadgroup_position_in_grid.y;
                uint lh = threadgroup_position_in_grid.z;
                const uint S_rt = uint(s_len);
                bool is_q = lh < uint(H);
                bool is_k = lh >= uint(H) && lh < 2u * uint(H);
                uint head = is_q ? lh : (is_k ? lh - uint(H) : lh - 2u * uint(H));
                uint channel_base = head * uint(D)
                    + (is_q ? 0u : (is_k ? uint(H) * uint(D) : 2u * uint(H) * uint(D)));

                T activated[4];
                float sumsq = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    uint channel = channel_base + lane * 4 + i;
                    float acc = 0.0f;
                    for (uint tap = 0; tap < 4; ++tap) {
                        uint input_row = row + tap;
                        const T xv = input_row < uint(NKEEP)
                            ? conv_state[input_row * uint(C) + channel]
                            : qkv[(input_row - uint(NKEEP)) * uint(RS) + channel];
                        acc += float(xv) * float(conv_w[channel * 4 + tap]);
                    }
                    const T conv = T(acc);
                    const auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));
                    const T act = conv * T((conv < T(0)) ? sy : 1 - sy);
                    activated[i] = act;
                    if (is_q || is_k) {
                        const float f = float(act);
                        sumsq += f * f;
                    }
                }

                if (is_q || is_k) {
                    // Stock L2 chain: x * rsqrt(sum(square(x), -1) + 1e-6) in FP32 with
                    // the dk^-0.5 query scale applied after the normalize, cast back to
                    // T once. Mirror the per-lane sequential partial sums and the fp32
                    // xor reduction tree of mx.sum over the head axis.
                    float tv = sumsq;
                    tv += simd_shuffle_xor(tv, short(16));
                    tv += simd_shuffle_xor(tv, short(8));
                    tv += simd_shuffle_xor(tv, short(4));
                    tv += simd_shuffle_xor(tv, short(2));
                    tv += simd_shuffle_xor(tv, short(1));
                    const float inv = metal::precise::rsqrt(tv + 1e-6f);
                    uint out_base = (row * uint(H) + head) * uint(D) + lane * 4;
                    for (uint i = 0; i < 4; ++i) {
                        const float l2 = float(activated[i]) * inv;
                        const T value = is_q ? T(l2 * float(q_scale)) : T(l2);
                        if (is_q) {
                            q_out[out_base + i] = value;
                        } else {
                            k_out[out_base + i] = value;
                        }
                    }
                } else {
                    uint out_base = (row * uint(H) + head) * uint(D) + lane * 4;
                    for (uint i = 0; i < 4; ++i) {
                        v_out[out_base + i] = activated[i];
                    }
                }

                if (S_rt < uint(NKEEP) && row == 0) {
                    for (uint old_row = 0; old_row < uint(NKEEP) - S_rt; ++old_row) {
                        uint dst = old_row * uint(C) + channel_base + lane * 4;
                        uint src = (old_row + S_rt) * uint(C) + channel_base + lane * 4;
                        for (uint i = 0; i < 4; ++i) {
                            conv_out[dst + i] = conv_state[src + i];
                        }
                    }
                }
                if (row + uint(NKEEP) >= S_rt) {
                    uint state_row = row + uint(NKEEP) - S_rt;
                    uint raw_base = row * uint(RS) + channel_base + lane * 4;
                    uint state_base = state_row * uint(C) + channel_base + lane * 4;
                    for (uint i = 0; i < 4; ++i) {
                        conv_out[state_base + i] = qkv[raw_base + i];
                    }
                }

        """

    static let normGateSource = """
            uint lane = thread_position_in_threadgroup.x;
                uint row = threadgroup_position_in_grid.y;
                uint head = threadgroup_position_in_grid.z;
                uint base = (row * uint(H) + head) * uint(D) + lane * 4;
                float xs[4];
                float sumsq = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    xs[i] = float(y[base + i]);
                    sumsq += xs[i] * xs[i];
                }
                // The gated RMSNorm runs entirely in FP32 and casts once at the end:
                // x * rsqrt(mean(x^2) + eps), then weight, then sigmoid(gate).
                float tv = sumsq;
                tv += simd_shuffle_xor(tv, short(16));
                tv += simd_shuffle_xor(tv, short(8));
                tv += simd_shuffle_xor(tv, short(4));
                tv += simd_shuffle_xor(tv, short(2));
                tv += simd_shuffle_xor(tv, short(1));
                float inv = metal::precise::rsqrt(tv / float(D) + float(eps));
                for (uint i = 0; i < 4; ++i) {
                    float t = float(norm_w[lane * 4 + i]) * (xs[i] * inv);
                    float zv = float(z[base + i]);
                    float sy = 1.0f / (1.0f + metal::precise::exp(metal::abs(zv)));
                    float sig = zv < 0.0f ? sy : 1.0f - sy;
                    out[base + i] = T(t * sig);
                }

        """

    // MARK: - Launch

    private static let inputNames = [
        "q", "k", "v", "a", "beta", "A_log", "dt_bias", "lower_bound", "state_in", "T",
    ]

    private static let recurrenceName = "novamlx_bailing_v3_kda_recurrence"

    private nonisolated(unsafe) static var blockedKernels: [String: MLXFast.MLXFastKernel] = [:]
    private nonisolated(unsafe) static var perCoreKernels: [String: MLXFast.MLXFastKernel] = [:]
    private nonisolated(unsafe) static var preworkKernel: MLXFast.MLXFastKernel?
    private nonisolated(unsafe) static var normGateKernel: MLXFast.MLXFastKernel?
    private static let kernelLock = NSLock()

    private static func blockedKernel(_ cfg: BlockedConfig) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            let key = "tb\(cfg.tb)_db\(cfg.db)_r\(cfg.rows)\(cfg.prefetch ? "_pf" : "")"
            if let k = blockedKernels[key] { return k }
            let k = MLXFast.metalKernel(
                name: "\(recurrenceName)_\(key)", inputNames: inputNames,
                outputNames: ["y", "state_out"], source: blockedSource(cfg), header: header)
            blockedKernels[key] = k
            return k
        }
    }

    private static func perCoreKernel(tb: Int, maxRows: Int) -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            let key = "tb\(tb)_r\(maxRows)"
            if let k = perCoreKernels[key] { return k }
            let k = MLXFast.metalKernel(
                name: "\(recurrenceName)_percore_\(key)", inputNames: inputNames,
                outputNames: ["y", "state_out"], source: perCoreSource(tb: tb, maxRows: maxRows),
                header: header)
            perCoreKernels[key] = k
            return k
        }
    }

    private static func prework() -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let k = preworkKernel { return k }
            let k = MLXFast.metalKernel(
                name: "novamlx_bailing_v3_kda_prefill_prework",
                inputNames: ["qkv", "conv_state", "conv_w", "q_scale", "s_len"],
                outputNames: ["q_out", "k_out", "v_out", "conv_out"], source: preworkSource)
            preworkKernel = k
            return k
        }
    }

    private static func normGate() -> MLXFast.MLXFastKernel {
        kernelLock.withLock {
            if let k = normGateKernel { return k }
            let k = MLXFast.metalKernel(
                name: "novamlx_bailing_v3_kda_prefill_norm_gate",
                inputNames: ["y", "z", "norm_w", "eps"], outputNames: ["out"], source: normGateSource)
            normGateKernel = k
            return k
        }
    }

    /// Which recurrence a prefill uses. Default `stock`: on an M4 Max the fused
    /// path measured only 2-10% on a KDA layer at 2048-8192 tokens (the layer is
    /// dominated by its six quantized projections), so it is opt-in until it
    /// pays for itself on a given GPU. NOVAMLX_BAILINGV3_KDA_RECURRENCE=blocked
    /// or =percore enables it (per-core is the one to try on NAX GPUs, M5 on).
    enum Recurrence: String {
        case perCore = "percore"
        case blocked = "blocked"
        case stock = "stock"
    }

    private nonisolated(unsafe) static var engagedVariants: Set<String> = []

    private static func engaged(_ variant: String) {
        kernelLock.withLock {
            guard !engagedVariants.contains(variant) else { return }
            engagedVariants.insert(variant)
            FileHandle.standardError.write(
                Data("[BailingMoeV3] KDA prefill fused, recurrence: \(variant)\n".utf8))
        }
    }

    /// Tests only: forces the stock path regardless of the configured recurrence.
    nonisolated(unsafe) static var fusedDisabledForTesting = false

    nonisolated(unsafe) static var recurrence: Recurrence = {
        if let v = ProcessInfo.processInfo.environment["NOVAMLX_BAILINGV3_KDA_RECURRENCE"],
           let r = Recurrence(rawValue: v.lowercased())
        {
            return r
        }
        return .stock
    }()

    /// NAX: macOS 26.2+ on an Apple GPU of generation >= 17 (MLX's is_nax_available).
    private static func isNaxAvailable() -> Bool {
        guard #available(macOS 26.2, *) else { return false }
        let arch = GPU.deviceInfo().architecture  // e.g. "apple-gpu-gen17"
        guard let idx = arch.lastIndex(where: { $0.isNumber }),
              let gen = Int(arch[idx...].filter(\.isNumber))
        else { return false }
        return gen >= 17
    }

    /// GPU core count from the IORegistry (AGXAccelerator gpu-core-count).
    static func gpuCoreCount() -> Int? {
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &iterator)
            == KERN_SUCCESS
        else { return nil }
        defer { IOObjectRelease(iterator) }
        var service = IOIteratorNext(iterator)
        while service != 0 {
            defer { IOObjectRelease(service) }
            if let value = IORegistryEntryCreateCFProperty(
                service, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)
            {
                if let number = value.takeRetainedValue() as? NSNumber { return number.intValue }
            }
            service = IOIteratorNext(iterator)
        }
        return nil
    }

    /// Threadgroups for the per-core kernel: one per GPU core when every core
    /// gets at most `pcMaxRows` even-aligned rows, else nil (blocked kernel).
    private static func perCoreThreadgroups(rows: Int, threadgroups: Int?) -> Int? {
        var ntg: Int
        if let configured = threadgroups {
            ntg = configured
        } else {
            guard let cores = gpuCoreCount(), rows <= cores * pcMaxRows else { return nil }
            ntg = cores
        }
        ntg = min(ntg, rows / 2)
        if ntg < 1 || 2 * ((rows / 2 + ntg - 1) / ntg) > pcMaxRows { return nil }
        return ntg
    }

    private nonisolated(unsafe) static var launchable: Set<String> = []
    private static let probeLock = NSLock()

    /// Whether this GPU runs the per-core kernel with `maxRows * 8` threads: a
    /// pipeline's thread limit depends on the GPU and the kernel's register
    /// use, and MLX only checks it when the kernel is evaluated, so probe one
    /// tiny launch per variant.
    private static func perCoreLaunchable(tb: Int, maxRows: Int, dtype: DType, dk: Int, dv: Int, heads: Int, ntg: Int)
        -> Bool
    {
        let key = "\(tb)_\(maxRows)_\(dtype)_\(dk)_\(dv)_\(heads)_\(ntg)"
        if probeLock.withLock({ launchable.contains(key) }) { return true }
        // The kernel is built outside probeLock (perCoreKernel takes kernelLock).
        let kernel = perCoreKernel(tb: tb, maxRows: maxRows)
        return probeLock.withLock {
            if launchable.contains(key) { return true }
            var ok = false
            _ = try? MLX.withError { box in
                let z = MLXArray.zeros([1, 1, heads, dk], dtype: dtype)
                let out = kernel(
                    [
                        z, z, MLXArray.zeros([1, 1, heads, dv], dtype: dtype), z,
                        MLXArray.zeros([1, 1, heads], dtype: dtype),
                        MLXArray.zeros([heads], dtype: .float32),
                        MLXArray.zeros([heads, dk], dtype: .float32),
                        MLXArray(Float(-5.0)),
                        MLXArray.zeros([1, heads, dv, dk], dtype: .float32), MLXArray(1),
                    ],
                    template: [("InT", dtype), ("Dk", dk), ("Dv", dv), ("H", heads), ("NTG", ntg)],
                    grid: (maxRows * 8 * ntg, 1, 1), threadGroup: (maxRows * 8, 1, 1),
                    outputShapes: [[1, 1, heads, dv], [1, heads, dv, dk]],
                    outputDTypes: [dtype, .float32])
                eval(out)
                try box.check()
                ok = true
            }
            if ok { launchable.insert(key) }
            return ok
        }
    }

    /// Fused conv+SiLU+L2 prework for one prefill chunk.
    ///
    /// `mixed` `[1, S, W]` in the activation dtype whose first `3 * heads * dim`
    /// columns are q|k|v, `convState` `[1, 3, C]` history, `convWeights` `[C, 4]`.
    /// Returns `(q, k, v, nextConv)` with q/k/v `[1, S, heads, dim]`.
    static func prework(
        mixed: MLXArray, convState: MLXArray, convWeights: MLXArray, qScale: Float, length: Int,
        heads: Int, dim: Int
    ) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
        let cDim = 3 * heads * dim
        let out = prework()(
            [mixed, convState, convWeights, MLXArray(qScale), MLXArray(length)],
            template: [
                ("T", mixed.dtype), ("H", heads), ("D", dim), ("C", cDim),
                ("RS", mixed.dim(-1)), ("NKEEP", 3),
            ],
            grid: (32, length, 3 * heads), threadGroup: (32, 1, 1),
            outputShapes: [[1, length, heads, dim], [1, length, heads, dim], [1, length, heads, dim], [1, 3, cDim]],
            outputDTypes: [mixed.dtype, mixed.dtype, mixed.dtype, mixed.dtype])
        return (out[0], out[1], out[2], out[3])
    }

    /// Fused gated-RMSNorm epilogue. `y`, `gate` `[1, S, heads, dim]`; the result is
    /// `[1, S, heads * dim]` in `y`'s dtype.
    static func normGate(y: MLXArray, gate: MLXArray, normWeight: MLXArray, eps: Float, heads: Int, dim: Int)
        -> MLXArray
    {
        normGate()(
            [y, gate, normWeight, MLXArray(eps)],
            template: [("T", y.dtype), ("H", heads), ("D", dim)],
            grid: (32, y.dim(1), heads), threadGroup: (32, 1, 1),
            outputShapes: [[1, y.dim(1), heads * dim]], outputDTypes: [y.dtype])[0]
    }

    /// Vector-gated delta rule over a prompt chunk (safe-gate variant).
    ///
    /// q, k, a: `[B, T, H, 128]`; v: `[B, T, H, 128]`; beta: `[B, T, H]` (sigmoid
    /// already applied); aLog: `[H]` fp32; dtBias: `[H, 128]` fp32; state:
    /// `[B, H, 128, 128]` fp32. Returns y `[B, T, H, 128]` in q's dtype and the fp32
    /// state, like the stock `bailingV3GatedDelta`.
    static func recurrence(
        q: MLXArray, k: MLXArray, v: MLXArray, a: MLXArray, beta: MLXArray, aLog: MLXArray,
        dtBias: MLXArray, lowerBound: Float, state: MLXArray, config: Recurrence
    ) -> (MLXArray, MLXArray)? {
        let (b, t, h, dk) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let dv = v.dim(-1)
        guard dk == 128, dv == 128 else { return nil }
        let dtype = q.dtype
        let inputs = [
            q, k, v, a.asType(dtype), beta.asType(dtype),
            aLog.reshaped([h]).asType(.float32), dtBias.reshaped([h, dk]).asType(.float32),
            MLXArray(lowerBound), state.asType(.float32), MLXArray(t),
        ]
        if config == .perCore {
            if !isNaxAvailable() {
                engaged("per-core on a non-NAX GPU (oMLX measured blocked faster there)")
            }
            if let out = perCore(inputs: inputs, dtype: dtype, b: b, t: t, h: h, dk: dk, dv: dv, tb: pcTB) {
                engaged("per-core")
                return out
            }
        }
        engaged("blocked (16 tokens x 64 value rows per threadgroup)")
        return blocked(inputs: inputs, dtype: dtype, b: b, t: t, h: h, dk: dk, dv: dv)
    }

    private static func blocked(
        inputs: [MLXArray], dtype: DType, b: Int, t: Int, h: Int, dk: Int, dv: Int
    ) -> (MLXArray, MLXArray) {
        let cfg = BlockedConfig()
        let out = blockedKernel(cfg)(
            inputs,
            template: [("InT", dtype), ("Dk", dk), ("Dv", dv), ("H", h)],
            grid: (cfg.threads * (dv / cfg.db), h, b), threadGroup: (cfg.threads, 1, 1),
            outputShapes: [[b, t, h, dv], [b, h, dv, dk]], outputDTypes: [dtype, .float32])
        return (out[0], out[1])
    }

    /// Per-core launch, or nil when the shape or device is not covered.
    private static func perCore(
        inputs: [MLXArray], dtype: DType, b: Int, t: Int, h: Int, dk: Int, dv: Int, tb: Int
    ) -> (MLXArray, MLXArray)? {
        guard dtype == .bfloat16 || dtype == .float16, t >= 1, tb >= 1 else { return nil }
        guard let ntg = perCoreThreadgroups(rows: h * dv, threadgroups: nil) else { return nil }
        let maxRows = 2 * ((h * dv / 2 + ntg - 1) / ntg)
        // k/q (2 bytes) + gate (fp32) for two head slots, v and beta per block
        let tgBytes = tb * (2 * 2 * (dk + 8) * 2 + 2 * (dk + 4) * 4 + maxRows * 2 + 2 * 4)
        guard tgBytes <= 32_768 else { return nil }
        guard perCoreLaunchable(tb: tb, maxRows: maxRows, dtype: dtype, dk: dk, dv: dv, heads: h, ntg: ntg)
        else { return nil }
        let out = perCoreKernel(tb: tb, maxRows: maxRows)(
            inputs,
            template: [("InT", dtype), ("Dk", dk), ("Dv", dv), ("H", h), ("NTG", ntg)],
            grid: (maxRows * 8 * ntg, 1, b), threadGroup: (maxRows * 8, 1, 1),
            outputShapes: [[b, t, h, dv], [b, h, dv, dk]], outputDTypes: [dtype, .float32])
        return (out[0], out[1])
    }
}
