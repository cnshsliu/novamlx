# NovaMLX-TIE

**Pitch:** Stream MoE and dense weights from SSD in explicit tiers so a model can run larger than unified memory.

NovaMLX-TIE（Tiered Inference Engine）把权重分成 wired / LRU / SSD mmap 三层，在统一内存装不下整模时仍从本机磁盘供数。根 README 将它写成 Mac 上跑大于内存模型的路径，并点名 141 GB 的 DeepSeek-V4-Flash-4bit 与 779 GB 的 V4-Pro（128 GB Mac）。

## Who it is for

模型大于本机统一内存，尤其是 MoE 专家层不能整模常驻的人。

## What it does

根 README 的对照与行为如下。

| | ollama / oMLX / llama.cpp | NovaMLX-TIE |
|--|---------------------------|-------------|
| 权重驻留 | OS page cache（不区分 MoE） | 三层：wired / LRU / SSD mmap |
| MoE | 热专家与冷专家同样可能被换出 | Router 预取 + 按专家的 LRU |
| 加载内存 | 整模进 RAM | 0 MB 增量（仅 tier0；README 举例 4.3 GB 模型约 700 MB） |
| 运行开销 | — | 相对 eager 约 2%，输出逐字节一致 |
| 大于统一内存 | README 记载 MoE 上会出现 kernel panic | 可以运行 |

- 挂在 `SwitchLinear` 与 `Linear` 上。README 写约 25 个 mlx-swift-lm 模型类可以自动套用，不必按模型写代码。
- 稠密策略 `.layer`：Llama / Mistral / Gemma / Phi / Qwen-dense。专家策略 `.expert`：V4 / Bailing / Qwen3-MoE / PhiMoE / DeepseekV3。
- 用内置的 Swift 转换器原地转换（模型页「Convert to TIE」，或下面的 admin API），然后按普通方式加载。出现 `tier-manifest.json` 时自动启用 TIE。请求 API 不变。超过 GPU 预算的模型在加载时会自动转换。
- README 记载的生产验证：真实 worker 进程、252 次 lazy `QuantizedLinear` 加载（sync hooks）、相对 eager 基线逐字节一致。

`features.md` 与 `features.zh-CN.md` 的目录没有 TIE 专节。本页只转述根 README。

## How to try

```bash
curl -X POST http://127.0.0.1:6591/admin/models/tie/convert \
  -H "Authorization: Bearer $NOVA_API_KEY" -H "Content-Type: application/json" \
  -d '{"modelId":"org/YourModel-4bit"}'
```

先卸载该模型。转换会在模型目录里写入 `tier0.safetensors`、`tie-shards/` 和 `tier-manifest.json`，原始分片移到 `source-shards/`（Remove TIE 可还原）。转换完成后按平常方式加载同一个模型 id。

## Limits / notes

- 上表中的 0 MB、约 700 MB、约 2%、141 GB、779 GB 均来自根 README，本页没有新的测量。
- README 指向的设计计划路径是本机路径 `/Volumes/WD/claude-data/plans/mac-ollama-omlx-bubbly-raccoon.md`（或开发记忆中的 `project-novamlx-tie.md`），不在本仓库里。
- 仓库内相关设计稿：`docs/superpowers/specs/2026-08-20-mtp-tie-turboquant-design.md`。该稿是设计文档；用户可见行为以根 README 的 TIE 一节为准。

## Ling 3.x 实测（2026-12，M4 Max 128 GB）

Ling-3.2-air（42 层，40 个 MoE 层 × 512 专家 × top-8，4-bit，包 73 GB）上的结论：

- **路由不可预测**：三段文本 × 200 token，上一 token 同层专家集覆盖下一 token 的 0.1–0.4%；最近 8 token 并集（64 专家窗口）每层覆盖 5–12%；上 token + 热度 top56 覆盖 10–20%。6 层一段全命中只有 1–4%，所以「预测窗口 + 整段验证」不可行，每个流式层一次路由读回省不掉。
- **读回的代价是 GPU 降频**：同一个编译片紧循环 0.7 ms，前面空 1 ms 变 3.0 ms、空 2 ms 变 4.1 ms；同流 keepalive kernel 无效。Python MLX 无此开销，是同步空档触发的 DVFS。
- **速度与常驻字节近似 1:1**（96 token、16 GB 流式缓存、机器 load 50–106）：0 层常驻 7.8 tok/s（39 GB）、8 层 9.6（48 GB）、16 层 10.0（56 GB）、24 层 11.6（62 GB）、32 层 19.9（67 GB）。Remove TIE 后单段编译 decode 服务端 **36.8–37.0 tok/s**（256 token，79.6 GB active）。
- 按层常驻旋钮：`NOVAMLX_TIE_RESIDENT_LAYERS=N`（或 `NOVAMLX_TIE_RESIDENT_SET=2,4,…`）让 N 个 MoE 层整表常驻（Ling 每层约 1.6 GB），这些层零读回、权重不被 eviction 清零。tiered 编译 decode 为 opt-in：`NOVAMLX_BAILINGV3_TIERED_DECODE=1`。
- 修过的坑：`TierHotPathCache` 以 `ObjectIdentifier(indices)` 做 key，对象释放后地址复用会命中上一 token 的专家集（16 GB 档输出乱码）；现已强引用 indices 对象。tiered `.mlaPre` 片曾漏传 hidden state，MLA post 拿错残差。
- 采集/验证工具：`NOVAMLX_TIE_ROUTES=<file>` 导出路由；`TIEDecodePerfTests`（`NOVA_TIE_MODEL`、`NOVA_TIE_PARITY=1`、`NOVA_TIE_MICRO=1`、`NOVA_TIE_LAYER_PROBE=1`）；`MLXSyncProbeTests`（`NOVA_MLX_SYNC_PROBE=1`）。

## Related

- 根 README 的「NovaMLX-TIE」一节
- [推理引擎](inference-engine.md)
- [内存管理](memory-management.md)
- `docs/superpowers/specs/2026-08-20-mtp-tie-turboquant-design.md`

语言：英文 README 原文，本页用中文转述，数字与标志符保持原文。`features.md` 未单列此功能。
