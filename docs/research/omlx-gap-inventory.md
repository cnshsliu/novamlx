# oMLX 移植清单（对齐进度与待办）

对照对象：`/tmp/omlx-src/omlx`（`_version.py` = 0.8.6 系）。Swift 侧 = 本仓库 `Sources/` 与本地包 `mlx-swift-lm/Libraries/`。
本页是**待移植项的账本**，不是功能说明书。每完成一项，把状态改成「已移植」并写上提交号。

标注约定：
- **已移植** = Swift 有对应实现，且接进了 Qwen4 的路径
- **部分** = 有等价机制，但不是 oMLX 的那种做法（写清差在哪）
- **没有** = grep 过没有对应符号
- **未核实** = 只看了 oMLX 侧的文件名/规模，没读正文，价值判断待补

---

## A. Qwen4-35B-A3B 解码 / DFlash 验证路径的内核

oMLX 目录：`patches/mlx_vlm_qwen4_exp_compat/`（17,135 行，22 个含 Metal 源码的文件）、`patches/qwen35_*.py`、`patches/row_exact_*.py`、`patches/moe_*.py`。

| oMLX | 规模 | 作用 | Swift 状态 | 备注 |
|---|---|---|---|---|
| `hc_fused.py`（`fused_forward`，decode/verify） | 1,933 行 | hyper-connection 的 norm/down/up/mix 折成 2–4 次启动 | **已移植** `MLXLMCommon/HyperConnectionFused.swift` | NAX、prefill、稠密路径没移 |
| `hc_fused.py` 的 `write=`（延迟写回 / NAX） | 同上 | 残差写入延到下一次启动，省一次张量读 | **部分**：`5f42d96` 内核、`436f03a` 接线。层内 attention → MLP 已使用；跨层延迟写回默认关，`NOVAMLX_QWEN4_HC_WRITE=1` 开 | NAX 那半是 M5 专用 |
| `qwen35_moe_routed_decode.py` | 1,383 行 | 路由专家 + 共享专家两次启动；含 `_gate_up_topk_kernel`（≤3 行时把 top-k 折进 gate/up） | **已移植** `MoERoutedDecode.swift`；`_gate_up_topk_kernel` 也已移植（`05f1824`，`Qwen4GateUpTopkTests`） | 开关 `NOVAMLX_QWEN4_GATE_UP_TOPK` |
| `qwen35_moe_router.py` | 805 行 | 路由 gemv + 每行 softmax/top-k/归一化 | **已移植** `MoERouterFused.swift` | 有 1 ulp 分数差，见 `Qwen4FusedRouterTests` |
| `qwen35_gdn_prework.py`（`_QWEN4_VERIFY_STEP_SOURCE`） | 2,395 行 | GatedDeltaNet 一步折成一个内核（conv/SiLU/qk L2/衰减/状态更新） | **已移植** `Qwen4GDNStepFused.swift` | |
| `qwen35_gdn_verify_fused.py` | 838 行 | 验证块的另一套 GDN 内核：不存逐步状态，缓存 k/v/a/b 行后惰性重放 | **部分**：Swift 回滚时重算保留前缀（`Qwen4Exp.swift` 的 `dflashRollback`） | 设计不同，不是简单没移 |
| `attn_fused.py` | 726 行 | 注意力：q/k norm + MRoPE 一次，SDPA + 门控两次 | **移过又删**：内核单独移植后实测 1 行验证 8.2 ms 对基线 8.1–8.7 ms，无提升，已回退。**按「全部移植」的要求需要重新接回**，且必须配上 `row_exact_qmv` 的堆叠投影才可能有效 | oMLX 仅在 GPU 类 "d" 启用；本机 M4 Max 是 "s" |
| `row_exact_qmv.py` / `row_exact_gemv.py` | 918 / 121 | 多个量化线性一次 tiled 启动，保证每行与单行解码逐位一致 | **已移植** `MLXLMCommon/RowExactQMV.swift` + `RowExactQMVKernels.swift`（`756210c`，`RowExactQMVTests`）；`row_exact_gemv.py`（普通 Linear 版）也已移植（`RowExactGemv{,Kernels}.swift`，`c911fde` 一并带入） | 两者都只被 `attn_fused` 调用，而它默认关 |
| `qsa_fast.py` | 2,253 行 | 稀疏 QSA：按块选中的 gather 注意力、decode 块选择掩码、池化索引键 | **部分**：单行 decode gather 已移植并默认开（`bdef8b1`）；多行 `contiguous_causal_gathered_qsa` 的可移植分支也已移植（`ac2aaf3` + 门控 `a9f2f7d`）但**默认关**；`masked_decode_sdpa(_rows)`、`pool_completed_index_keys` 侧车 **没有** | 关闭的原因见 F 节：补齐 oMLX 两条前置条件后，ctx 3000 上 1/2 行 11.2/13.9 ms 对 13.0/15.2 ms，4/6 行反而 38.6/36.2 对 14.4/18.3 ms |
| `qsa_batch_rows.py` / `qsa_nax.py` | 未计 | 批量行的 QSA / NAX 版 | **没有** / M5 专用 | |
| `qwen35_verify_qmm.py` | 1,700 行 | 验证形状（M = 1 + 草稿深度）的量化矩阵乘，普通 qmm 在这种行数上每行代价高 | **没有** | 中等价值，正文未读 |
| `qwen35_verify_sdpa_split.py` | 1,047 行 | 验证 SDPA 拆分 | **没有** | 未核实 |
| `qwen35_moe_weighted_sum.py` | 242 行 | 专家输出加权和 | **没有** | 未核实 |
| `qwen35_moe_gate_up.py` | 370 行 | gate/up 融合 | **已移植**（`fuseGateUp`） | |
| `qwen35_packed_linear.py` | 800 行 | 打包线性 | **未核实** | |
| `qwen35_q4_mlp.py` | 932 行 | Q4 MLP 专用路径 | **没有** | 未核实 |
| `moe_verify_gather.py` | 479 行 | 验证的按专家 gather | **已移植** `MoEVerifyGather.swift` | |
| `moe_routes.py` / `moe_slot_cache.py` / `index_cache.py` | 289 行等 | 路由缓存、槽位缓存 | **未核实** | 多半是辅助 |
| `batched_decode_qmm.py` | 未计 | 与模型无关的批量解码 qmm | **没有** | 未核实 |
| `turboquant_kv.py` + `turboquant_attention.py`（1,173 行） | | KV 量化与量化 KV 上的注意力 | **部分**：Swift 有 `TurboQuantKVCache.swift` / `TurboQuantKernels.swift`，但 Qwen4 的 QSA 缓存是否走量化未核实；oMLX 对该模型也把 QSA 缓存留在浮点 | |
| `specprefill.py`（1,137 行）+ `specprefill_enabled` 设置 | | 用草稿模型投机 prefill | **没有** | 引擎级功能，价值待评 |
| `qwen35_fa256_attention.py`、`qwen35_gdn_chunked.py`、`qwen35_ane_prefill.py`、`qwen35_padded_row_attention.py`、`qwen35_deferred_realign.py` | | prefill / M5 / 批量 MTP 回滚 | **没有** / 不适用 | ANE 与 NAX 是 M5；deferred_realign 的调用方不含 qwen4_exp |

## B. 其他模型族的内核（Swift 侧状态大多未核实）

oMLX 有专门补丁、本仓库有或可能有对应模型的族。规模取自 `patches/` 行数。

| 族 | oMLX 补丁（行数） | NovaMLX 有模型吗 | 内核是否对齐 |
|---|---|---|---|
| DeepSeek V4.1 | `deepseek_v41`（17,279） | 有（`DeepseekV41OfficialLoader`、`DeepseekV41Engram`） | 未核实 |
| GLM-5.3-Flash | `mlx_vlm_glm5_next_compat`（9,893）、`glm53_kda_prework/recurrence`、`glm_moe_dsa`（4,209）、`glm5_next_mlx_lm` | 有（`Glm5NextModel`、`Glm5ChatDecode`） | 未核实 |
| MiniMax M3 | `mlx_vlm_minimax_m3_compat`（8,893）、`minimax_m3_mlx_lm`、`minimax_m3_dspark` | 有（grep 到 minimax） | 未核实 |
| Inkling 2 | `inkling2`（8,576）、`mlx_vlm_inkling_compat` | 没有 | 未核实 |
| Hunyuan V4 | `hy_v4`（5,199） | 有 `hy_v4` 相关？（`hy_v3` 没搜到） | 未核实 |
| MIMO v2 | `mimo_v2`（4,179） | 有（mimo） | 未核实 |
| Kimi K3.1 / K2 horizon | `kimi_k31`、`k2_horizon`（1,261） | 有（kimi） | 未核实 |
| ERNIE 5.5 | `ernie5_5`（2,469） | 有（ernie） | 未核实 |
| Raon1 mini / Laguna / Step3.7 / Moondream2 / Ming3 DiT | `raon1_mini`(2,154)、`laguna`(986)、`step3p7`、`moondream2_compat.py`、`ming3_dit_kernels.py` | 没有 | 不适用（先要模型支持） |
| Gemma 4 | `gemma4_moe_decode.py`、`gemma4_verify_kernel.py`、`gemma3_prefill_linear.py`、`gemma4_audio.py` | 有 Gemma 支持 | 未核实 |
| Bailing/Ling 混合 | `bailing_hybrid`（1,390） | 有（`BailingHybridModel`、`BailingV3KDAKernels`） | 未核实 |
| Muse / Glimmer / Spark | `mlx_vlm_muse_glimmer_compat`(1,292)、`muse_spark` | 有（muse/spark） | 未核实 |
| Flint | `flint_decode.py` | 有（大量 `Flint*.swift`） | 未核实 |
| M5 专用 gather qmm | `m5_gather_qmm*.py`（2,349 + 1,658） | 不适用 | M5 only |
| `m1_verify_mma.py`、`sdpa256_attention.py`、`llama4_attention.py`、`lfm3_rope.py`、`modernbert_attention.py`、`bonsai_t5_load.py`、`qwen38_modelopt_mixed.py`、`fp4_expert_rows.py`、`qwen35_oq_a8.py` | | | 未核实 |

## C. 引擎与服务层（oMLX 侧确认存在；Swift 状态除注明外均未核实）

来自 `omlx/model_settings.py`、`omlx/settings.py`、`omlx/*.py`、`docs/`：

- **DFlash 相关设置**：`dflash_verify_mode`（fixed/adaptive）、`dflash_block_size`、`dflash_window_size`、`dflash_draft_quant_enabled` + `dflash_draft_quant_group_size/weight_bits`（草稿权重量化）、`dflash_draft_model`。Swift：自适应验证长度、块宽、4-bit 草稿已加载；**草稿量化开关**与**窗口大小**未核实。
- **MTP**：`mtp_enabled`、`mtp_adaptive_max_depth`、`mtp_fixed_depth`、`vlm_mtp_*`（带图 MTP）。Swift：Qwen4 原生 MTP 有（深度 2，opt-in）；**自适应深度**、**VLM MTP** 没有。
- **投机 prefill**：`specprefill_enabled` / `_draft_model` / `_threshold` / `_keep_pct`。没有。
- **量化与加载**：`oq.py`（oQ 家族）、`affine4.py`、`a8_prefill_enabled` + `a8_prefill_min_tokens`、`activation_fp16_enabled`、`qwen35_oq_a8.py`、`qwen38_modelopt_mixed.py`、`model_type_override`。Swift：oQ 权重能加载；**a8 prefill**、**fp16 激活**未核实/没有。
- **内存与 SSD**：`qwen4_ple_ssd_offload`、`deepseek_v41_engram_ssd_offload`、`hy4_engram_ssd_offload`、`moe_expert_offload_enabled` + `moe_expert_offload_resident_fraction`、`virtual_tensors.py`、`paged_ssd_cache_dir/max_size`、`ssd_sidecar`、`gdn_ssd_split_enabled` / `gdn_ssd_pending_max_size` / `gdn_sidecar_precision` / `gdn_snapshot_storage`、`process_memory_enforcer.py`、`memory_monitor.py`、`residency.py`、`vlm_batch_kv_capacity.py`、`gpu_power_limit_w`。Swift：本仓库有自己的 TIE 三层权重分层（`docs/features/tie.md`）与 wired 票据；**PLE/engram 的 SSD 卸载**、**GDN 状态的 SSD 侧车**、**按专家的 resident fraction** 没有。
- **prefill 辅助 / 分布式**：`prefill_helper_layers`、`prefill_helper_node_id`、`distributed_inference_enabled`、`docs/distributed-cluster.md`、`heterogeneous-cluster.md`、`qwen35_ane_prefill_*`（一整套 ANE/CPU 分工的 prefill 开关）。Swift：有 `NovaMLXDistributed`，**异构集群与 ANE 分工**没有。
- **KV / 缓存**：`turboquant_kv_*`、`cache_reasoning_output`、`ssd_cache_dir` + `ttl_seconds`、`index_cache_freq`。Swift：前缀缓存分热 RAM 与 SSD 两层（`docs/features/kv-cache.md`）；GDN 混合模型仍 RAM-only。
- **循环/推理控制**：`loopcd_enabled` + `loopcd_skip_thinking`、`thinking_budget*`、`preserve_thinking*`、`reasoning_parser`、`guided_grammar*`、`chat_template_kwargs`、`forced_ct_kwargs`、`repetition_penalty`。Swift：thinking budget 与 grammar 有；**loopcd（循环重复检测）**、**reasoning_parser 族**未核实。
- **其他**：`lora_adapter`、`gguf.py`、`websearch.py`（Brave/DDGS）、`usage_history.py`、`server_metrics.py`、`model_profiles.py`（`expose_as_model`、`model_alias`、`is_pinned/favorite/hidden`）、`experimental` 文档。Swift：模型目录与 catalog 有；**LoRA**、**GGUF**、**服务端 web_search** 没有（服务端搜索与「本地运行」定位冲突，见 `TODO.md` 的审计记录）。

## D. 执行顺序（按「移植就对了」排的队，不再拿实测当门槛）

1. `qsa_fast`：gather 稀疏注意力 —— **单行与多行都已移植**（`bdef8b1`、`ac2aaf3`），多行默认关（F 节的测量）；剩 `masked_decode_sdpa(_rows)` 与池化索引键侧车
2. `row_exact_qmv` / `row_exact_gemv`：堆叠投影 —— **都已完成**：qmv `756210c`（并接进 `projectedTogether` 与 `o_proj`，`c911fde`/`c875082`），gemv 的接线与测试 `3d83b4f`（此前内核存在但无调用点、无测试）。可达性受 `attn_fused` 开关限制，见 G 节
3. `attn_fused`：重新接回（依赖第 2 项才有意义）
4. `qwen35_verify_qmm` —— **sg8 / split-K / msg / mma / vk_group_sg8 都已移植**（`3c64e00`、`6c3fd79`、`f4d8e8d`、`5bf8a1f`；group 版已接进注意力四投影的堆叠启动），整体**默认关**（`9ed221d` 的实测）；剩 armed 验证器与 `sums` 侧车。`qwen35_moe_weighted_sum` 经查是 prefill + M5 专用，不移植
5. `_gate_up_topk_kernel` **已完成**（`05f1824`，fixture 重建后 `24ccb19` 恢复数值断言：1/2/3 行逐位相同）；`hc_fused` 的 `write=` 内核与**模型侧接线都已完成**（`5f42d96`、`436f03a`），默认关（p9 实测无差别）
6. `qwen35_packed_linear`、`qwen35_q4_mlp`、`qwen35_verify_sdpa_split`
7. B 节里各模型族的解码内核（逐个族核对，先 DeepSeek V4.1 与 GLM-5.3，两边都有模型）
8. C 节的开关类功能：**草稿就地量化已移植**（`c6df067`，默认关）、**自适应 MTP 深度已移植**（`9e661df`，默认关；端到端被 F 节的 FP8 加载缺陷挡住）；a8 prefill、PLE/engram SSD 卸载、specprefill、loopcd 未做
9. 未核实项补核：读正文，确认是否 M5 专用、是否真缺

第 1–6 项都在 Qwen4 的解码路径上，可以直接接进现有 `Qwen4Exp.swift`。B、C 两节的绝大多数行状态标着「未核实」，动它们之前要先读 oMLX 正文确认前提，否则会像 `attn_fused` 那样白做一遍（那次是我照抄了只适用于普通 `Linear` 的门控条件，在 4-bit 检查点上永远不成立）。

## E. M4 Max 上的实测记录（为什么三项移植默认关）

| 项 | 提交 | 真实权重验证前向（开 / 关） | 结论 |
|---|---|---|---|
| `attn_fused` + 堆叠投影 | `c911fde` | 1/4/6/8 行：8.9/16.1/31/73 ms 对 8.2/12.2/14.5/16.7 ms | 默认关（`NOVAMLX_QWEN4_ATTN_FUSED=1` 开） |
| `vk_qmm` 接 verify lm_head | `9ed221d` | 4/6/8 行：12.47/15.46/17.59 ms 对 12.48–12.62/15.17–15.23/17.08–17.39 ms | 默认关（`NOVAMLX_QWEN4_VERIFY_QMM=1` 开） |
| 逐行 QSA gather（单行） | `bdef8b1` | 与掩码扫描逐位相同，KV 访问受预算封顶 | 默认开 |
| QSA 窗口 gather | `ac2aaf3` + `5107758` | 掩码改成"恰好 k 块"后逐位相同 | 需先跑 mlx-lm 对照再默认开 |

共同原因：oMLX 的这些内核与线程几何是在 class "d" GPU 和 M5 上调的，它的文档里也写明了只在 "d" 上启用
`attn_fused`。移植是照搬，启用条件必须本机复核，这两件事分开做。

## F. 被测量的空白挡住的项（2026-12-12）

- **FP8 检查点加载在 `mlp_hyper_connection.block_inject_weight` 上 keyNotFound**（`Qwen4MtpDecodeTests`；固定深度与自适应深度两种配置同样失败）。索引里该键存在，`fuseInjectIfUniform` 由 12-09 `8d8508b`（DFlash2 那轮）引入，而 FP8 的 MTP 测量早于它 → 判定为那次改动留下的既有缺陷，不是这几轮的移植造成的。它挡住了 `MTPDepthController` 的端到端验证与原生 MTP 回归。
- 全库测试偶发失败：同一条 QSA 用例合跑失败、单跑通过。这些内核测试翻转进程级静态量，`Qwen4KernelTestGate` 的锁覆盖不了跨文件并发，需要把它们放进显式 `.serialized` 套件。

## G. 核对记录（2026-12-12 09:20 修订）：账本与仓库实际状态

核账方式：对页面引用的每个 7 位提交号跑 `git cat-file -e`（两个仓库分别查），并对每项
"已提交"的能力直接在树里找它的符号与开关。**上一版 G 节的判断是错的，本版为更正。**

- 内核侧提交**全部真实存在于 `mlx-swift-lm`**（`bdef8b1`、`74eb71a`、`5107758`、
  `05f1824`、`3c64e00`、`f4d8e8d`、`6c3fd79`、`9ed221d`、`c875082`、`436f03a`、
  `ac2aaf3`、`a9f2f7d`、`5bf8a1f`、`c3dc650`、`24ccb19`、`93e1241`、`383e321`、
  `746db6e`、`c2eb434`、`c911fde`、`756210c`、`c94c8e4`、`cffd6e5`、`3d83b4f`）。
- 引擎侧在 `novamlx` 存在的有 `c6df067`、`9e661df`、`02b754c`、`5ca4e89`、`509981a`、
  `4f6cced` 与今天的仪器提交。
- **"三件主仓库仪器丢失"是误判。** 我拿自己记忆里的标识符（`Q4E`、
  `NOVA_Q4_VERIFY_PPROF`、`Q4-DFLASH-TRACE`）当 grep 模式，没命中就当成不存在：
  1. 逐轮可见性**一直都有**：`SpeculativeDecoding.RoundStats.trace` 输出
     `verified=/accepted=/roundMs=/verifyMs=/draftMs=/gapMs=`；`MLXEngine` 四处
     `[DFlash:tag]` / `[DSpark:tag]` 打印它（3400/3465/3580/4451）；`ab-omlx.sh` 正是按
     `[DFlash:` 解析。`Qwen4DFlashTests.swift:132` 另有一行汇总
     `roundMs=… gapMs=… bigGaps= dense= draft= verify= accept= roll=`。
  2. 分段验证剖析**也在**：`NOVA_Q4_VERIFY_PROF=1`（`Qwen4DFlashTests.swift:150`，
     配 `NOVA_Q4_VERIFY_N` / `NOVA_Q4_CTX` / `NOVA_Q4_VERIFY_MODE` / `NOVA_Q4_VERIFY_MAX`）。
     p1..p15 那张 1/2/4/6/8 行毫秒表**可一键复现**。
- `b3ec74e` 的实测 `hcWrite=1200 / 1880` 统计的是 HC 写回调用，不是轮数，也不能证明跨层延迟写回已启用。那次传入的 `NOVA_Q4_HC_WRITE` 不是有效开关。两种回滚的 `firstDiff` 分别为 26、66，未通过 >100 的断言。
- 新的 `Qwen4PathTrace` 只在被测迭代期间收集构图调用次数，不是 GPU 完成次数。`hcWrite` 包含层内和跨层，`hcTail` 只计跨层融合成功的子集；`fusedAttention` 计融合注意力调用，`rowExactGemv` 计普通投影个数，4-bit 权重不应命中 GEMV。
- 对照命令：分别取 `N=0` 和 `N=1`，运行 `NOVAMLX_QWEN4_HC_WRITE=$N NOVA_Q4_DFLASH_E2E=1 Scripts/test-release.sh --filter Qwen4DFlashEndToEndTests`。同时核对 `hcDeferred` 和 `hcTail`，不要仅凭 `hcWrite` 判断。
- `row_exact_gemv` 此前**没有测试也没有调用点**（`c911fde` 只带进内核，我当时说的
  "附带测试通过"混指了 qmv 的用例）。现在有了：`3d83b4f` 的 `RowExactGemvTests`
  （rows 2/3/4/7/8/16 逐位等于单行乘积；单行、`k % 128 != 0`、rows > 16 一律拒绝）。
- 教训：**断言"不存在/丢失"前，先把树里真实存在的标识符列全**（`grep -rn "NOVA_Q4"
  Tests Sources`、`grep -rn "DFlash:" Sources`），一次记忆式 grep 不命中不构成证据。
  上一条待办"重建丢失的仪器"据此作废。

## H. 首次分歧的 Logit Lens

```bash
NOVA_Q4_LENS=1 NOVA_Q4_DFLASH_E2E=1 NOVAMLX_QWEN4_HC_WRITE=0 NOVAMLX_QWEN4_ATTN_FUSED=0 \
  Scripts/test-release.sh --filter Qwen4DFlashEndToEndTests > /tmp/q4-lens-release.log 2>&1
python3 Scripts/q4-logit-lens.py /tmp/q4-lens-release.log
```

`NOVA_Q4_LENS_AT` 默认采集普通解码输出索引 `26,66`，若首次分歧改变，按日志提示改索引重跑。两种路径都对同一位置的残差应用单行最终混合器和输出头。层号从 0 开始；每层在 GDN/QSA 后和 MoE 后各读一次。分差为普通解码胜者的 logit 减 DFlash 胜者的 logit；`delta` 为 DFlash 分差减普通分差，`change` 是相邻读数的 delta 之差。负的 change 表示相对偏向 DFlash 胜者。最终读数必须与实际采样的两个 logits 相同，才采信曲线。E2E 原有的一致性断言独立保留。

2026-12-13，M4 Max，4-bit text，`mlx-swift-lm` `f023be8`：两次 40 层 × 2 子层，最终四对 logits 均精确复现；原 `firstDiff > 100` 断言仍失败。

| 输出索引 | 首个非零 RMS | 最大单步 change | 最大累计偏移（首次） | 持续排名分歧开始 | 最终 delta |
|---|---|---|---|---|---|
| 26，in-place | L1 GDN 5.19e-6 | L37 GDN −0.65625 | L32 MoE −1.53125 | L39 MoE | −0.25 |
| 66，replay | L1 GDN 6.15e-6 | L38 MoE −1.0 | L38 MoE −1.5 | L38 MoE | −1.5 |

最大绝对 change 不等于最大累计偏差，也不证明该子层的实现有误：输入状态已可能不同，且最后的混合器是非线性的。诊断模式保留中间张量，吞吐不作基准。
