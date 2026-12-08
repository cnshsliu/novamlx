# Qwen4-35B-A3B

**Pitch:** Qwen4-35B-A3B (`qwen4_moe`) on Apple Silicon: a 4-bit pack that loads in about 30 GB of unified memory, reads images, and chats with thinking on or off.

在 Apple Silicon 上按文本 LLM 加载 Qwen4-35B-A3B。`model_type` 为 `qwen4_moe`（文本配置 `qwen4_moe_text`）。目录状态是 preview：输出正确，解码速度还没有调优。

## Who it is for

已经在 Mac 上用 NovaMLX 跑本地模型，想试 Qwen4 第一款 MoE 的人。纯文本用 `-4bit-text`；要看图用带视觉的 `-4bit`。官方 `Qwen/Qwen4-35B-A3B-FP8` 也能加载，原生 MTP 头已接进 App（opt-in，默认关闭）。

## What it does

transformers 的 `Qwen4Moe*` 类都直接继承 `Qwen4Exp*`，所以 NovaMLX 复用 Qwen3.8-Flash-Next 的 `qwen4_exp` 实现（GatedDeltaNet + QSA 稀疏注意力、mHC 超连接、256 专家每 token 8 个加共享专家、第 2 层的 n-gram PLE），只是配置值不同：hidden 2048、40 层、`hc_lowrank` 256。

| 仓库 | 磁盘 | 统一内存（实测） |
|------|------|------------------|
| `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB（7 个 safetensors） | 加载后 MLX active 29,817 MB |
| `mlx-community/Qwen4-35B-A3B-4bit`（带视觉） | 32.2 GB | 加载后 MLX active 30,668 MB |

这份是 mlx-lm 转换的，权重布局与 HF / mlx-vlm 不同，`sanitize` 会自动识别并转换：

- n-gram 表按 head 一张（`ngram_embedding.<h>`，共 16 张、每张约 1,000 万行的素数长度），不是等分的 `shard_N`。
- `1 + w` 的 norm 已折叠进权重（`linear_attn.norm` 除外），加载时减回 1。
- `block_inject_weight` 并进了 `input_mix_weight_down` 的最后 `hc_count` 行，加载时保持合并（解码时一次矩阵乘同时算出两者）。
- n-gram 哈希常量不在检查点里，从 config 重建。

上游 chat template 里有 `for message in messages + [none]` 和 `for call in … or []`，swift-jinja 2.3.5 解析不了（`for … in` 后只接受 filter 表达式，`call` 是保留字）。NovaMLX 按 `qwen_Qwen4MoeForConditionalGeneration` 换成内置的 `qwen4_moe.jinja`，只加了括号、改了循环变量名。

## 看图（`-4bit`）

两份检查点的 `architectures` 和 `model_type` 都是 `Qwen4MoeForConditionalGeneration` / `qwen4_moe`。区别只在 `vision_config`：有它的走 VLM 路径，没有的（`-text`）仍是 LLM。

- 视觉塔：27 层 ViT（hidden 1152、16 头、patch 16、2×2 合并、输出 2048），和 Qwen3-VL 的塔一致，直接复用。mlx-lm 把 patch embed 存成 Linear `[1152, 1536]`，加载时 reshape 成 Conv3d；视觉塔保持 bf16。
- 预处理：`preprocessor_config.json` 没写 `processor_class`，按 `qwen4_moe` 映射到 Qwen3-VL 处理器（smart_resize 以 32 为倍数、均值/方差 0.5、双三次）。640×420 的图缩到 640×416，即 260 个图像 token。
- 位置：图像 token 用交错 MRoPE（t, h, w，`mrope_section` [11, 11, 10]），照 mlx-lm PR #2141 的 `_image_deltas`。图像之后的文本从最大位置加一继续，偏移存在每层的 `QSAKVCache` 上，解码仍走 1-D RoPE。纯文本 prompt 不受影响。

## How to try

可以从 ModelScope 下载：先用 `https://modelscope.cn/api/v1/models/mlx-community/Qwen4-35B-A3B-4bit-text/repo/files?Recursive=true` 列出文件，再把每个 `https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/master/<path>` 交给 `aria2c -i <list> -x 16 -s 16 -j 4 -c`。

放进模型目录后加载，然后对话。思考由模板控制：默认 `reasoning_effort` 为 high；`chat_template_kwargs: {"enable_thinking": false}` 关闭思考。

## Measurements

M4 Max 128 GB，Release 构建，模型在 PCIe SSD `/Volumes/Samsung768`：

- 加载约 11 s（USB 盘 `/Volumes/WD` 上是 493–651 s）。MLX active 29,817 MB。
- App 流式解码约 62 tok/s（800 token，每 50 token 一窗 61.8–64.0，avgTPS 62.0–62.3），TTFT 约 0.1 s。
- 进程内探针（`Qwen4MoeDecodeSpeedTests`，`NOVA_Q4_DECODE=1`，Release）64.4–66.4 tok/s。同一份权重在 mlx-lm（`7b35ab5`）上，同样每 token 同步一次，是 64.0–66.5 tok/s。

早先记的 5.3 tok/s 是三个问题叠在一起：

1. App 是 Debug 构建。
2. 加载后补进去的 n-gram `weightScale` 和减 1 后的 norm 权重是 float32，整条残差流被提升成 float32，每个矩阵乘和逐元素运算都多读写一倍字节。现在跟检查点保持 bf16。
3. 宿主为自己进程里的图像模型设置了 `MLX_MAX_OPS_PER_BUFFER=1` / `MLX_MAX_MB_PER_BUFFER=1`，worker 继承了它，于是每个算子提交一个 Metal command buffer，解码速度减半（29.6 对 61 tok/s）。现在 worker 启动时不带这两个变量；需要时用 `NOVAMLX_WORKER_MLX_MAX_OPS_PER_BUFFER` / `NOVAMLX_WORKER_MLX_MAX_MB_PER_BUFFER` 显式给 worker 设。

另外 `hc_norm` 等 RMSNorm 和 GDN 的 q/k L2 norm 改用 `MLXFast.rmsNorm`，与 mlx-lm 一致。之后又减少了每步的 GPU 小算子（约 7,000 → 6,500，mlx-lm 约 6,000）：

- norm 的 `1 + w` 和单位权重在权重不变时只算一次，不再每步重建。
- Swift `Float` 与 bf16 数组相乘会每步生成 float32 标量再加一个 `AsType` 内核；hyper-connection 混合、GDN q/k、PLE gate 里的常量改成缓存好的 bf16 数组。
- GDN 的衰减 g 和 beta 合成一个 `compile` 内核（mlx-lm 的 `compute_g` 也是编译的），通过新的 `gatedDeltaUpdate(q:k:v:g:beta:state:mask:)` 传入。

同机交替测：58.0 → 61.2 tok/s（进程内），App 54 → 58 tok/s。

最后两步：

- mlx-swift 升到上游 main（0.33.0+8，mlx v0.32.4），并用 `Scripts/patch-mlx-bf16-scalar.swift` 让 `MLXArray(bfloat16:)` 直接按 bf16 位构造标量，不再经过 float32 + `AsType`（已提交上游 PR ml-explore/mlx-swift#534）。进程内 61 → 62–64 tok/s。
- 解码（L == 1）时，hyper-connection 的门控（silu / 2·sigmoid）、混合（sigmoid · streams 求均值）和 inject 各编成一个 `compile` 内核（`Qwen4ExpFused`），每步 GPU 算子 5,791 → 5,071（mlx-lm 6,011）。prefill 仍走普通算子。进程内 64.4–66.4 tok/s，App 约 62 tok/s。

看图对照（同一张 640×420 图：左红圆、右蓝方、下方黑字 "NOVA 42"；关思考、贪心）：

- mlx-lm PR #2141：`A red circle and a blue square are displayed side by side, with the text "NOVA 42" written below them.`，296 个 prompt token。
- NovaMLX API：逐字相同，296 个 prompt token，27 个输出 token。进程内对照（`Qwen4MoeVisionTests`，`NOVA_Q4V=1`）喂同一份像素，前 29 个贪心 id 到 `<|im_end|>` 为止完全一致，首步 top-2 相同。
- 带图解码：300 token 左右的描述在 App 里约 44 tok/s（含 prefill 的端到端），开思考 400 token 约 58 tok/s。

## 官方 FP8 权重与原生 MTP

`Qwen/Qwen4-35B-A3B-FP8`（60 GB，33 个分片）只有路由专家和 PLE n-gram 表是 E4M3，其余 BF16。加载时：

- 专家按 128×128 块乘 `weight_scale_inv` 反量化，再重量化成 8-bit affine（group 64）。整套 bf16 专家要 66 GB，8-bit 约 35 GB。
- PLE 表保持 E4M3 字节（20 GB），查表后才解码，并乘上检查点里的 `weight_scale`。
- 分词器取 `tokenizer-compat/`（顶层只有 tiktoken）。chat template 用内置的 `qwen4_moe.jinja`。

进程内（Release，`Qwen4MtpDecodeTests`，`NOVA_Q4_MTP=1`）：加载约 100 s，RSS 约 45 GB，关思考贪心输出连贯。机器上同时有别的负载，绝对速度在 13–40 tok/s 之间浮动，只看同一轮里的相对值：

| 提示（200 token） | 普通贪心 | MTP depth 1 | depth 2 | depth 3 |
|---|---|---|---|---|
| 写 Python 合并有序列表 | 21.0 / 21.7 | 31.0（接受 96%） | 34.6（81%） | 26.0（64%） |
| 写灯塔看守人的长故事 | 23.5 / 22.7 | 21.5（59%） | 17.2（41%） | 15.2（28%） |

普通贪心两列是 MTP 前后各测一次。代码类提示 depth 2 快约 1.6 倍，散文提示 MTP 反而慢。

MTP 流与普通贪心不是逐 token 一致：验证是一次块前向，与逐 token 解码在 bf16 下 logits 差约 0.6–1.9。代码提示在第 52 个 token 分叉，分叉点两个候选的 logit 差为 0（并列）。散文提示在第 4 个 token 分叉，差 0.375。两条流都是有效的贪心解码。


### 在 App 里打开

原生 MTP 默认关闭（opt-in）。请求里带 `"use_mtp": true`，或在模型设置里把 `native_mtp` 显式设为 `true`，纯文本、贪心（temperature 0）、无 grammar 的请求就走 `Qwen4MtpTokenIterator`，深度 2（`NOVAMLX_QWEN4_MTP_DEPTH` 可改，1–7）。路由规则在 `Qwen4MtpRouting`（`Qwen4MtpRoutingTests`）：

| 条件 | 结果 |
|---|---|
| 未请求（`use_mtp` 未设，`native_mtp` 未显式开） | 普通解码 |
| 请求或设置里关掉 | 普通解码 |
| temperature > 0、JSON schema / 正则 / GBNF | 普通解码 |
| 命中前缀缓存（cache offset > 0）或 cache 无法回滚 | 普通解码 |
| 检查点没有 `mtp.*` 头，或提示不足 2 token | 普通解码 |
| 其余贪心文本请求 | MTP，depth 2 + bonus |

带图请求仍走 VLM 路径，不用 MTP。模型页的 Spec Boost 开关和状态接口（`native_mtp_enabled`）对 Qwen4 报告的是生效值：未设置时显示"关"，与实际路由一致（`NativeMtpPolicy`）。

### DFlash2 草稿模型（默认开启）

Qwen4-35B-A3B 的贪心请求（temperature 0）自动挂上 DFlash2 块草稿模型：优先用 `exalandru/Qwen4-35B-A3B-Dflash2-MLX-4bit`（386 MB，4-bit），其次是原版 BF16 的 `RadixArk/Qwen4-35B-A3B-Dflash2`。草稿模型只要在磁盘上就会挂，不必常驻；`temperature > 0` 或 `use_mtp: false` 的请求仍走普通解码。下载：`Scripts/ms-download.sh RadixArk/Qwen4-35B-A3B-Dflash2`（ModelScope，aria2c）。

实现要点（与 oMLX 0.8.6 对齐）：

- 抽头：`target_layer_ids` 里的 `t` 取第 `t + 1` 层 PLE 之后、混合过的 attention 输入 `[B, L, 2048]`，五个抽头拼成 10240 维（`Qwen4ExpTextModelInner.dflashForward`）。
- 草稿上下文：prompt 和每轮接受的 token 的全部抽头行都进上下文，不只最后一行；滑窗层只保留最近 2047 行。
- 部分接受时不重跑主干：验证时记录 GatedDeltaNet 和 PLE 的输入，`dflashRollback` 从验证前状态重算保留前缀，attention 缓存按 `trim` 截掉（QSA 索引键一起回滚）。回滚中位数从约 20 ms 降到 0.4 ms。`NOVAMLX_DFLASH_REPLAY_ROLLBACK=1` 改回快照加重放。
- 验证块（≤16 行）也走编译过的 hyper-connection gate/mix/inject 内核。
- 自适应验证长度按 Qwen4 实测成本（固定 1.0 + 每行 0.12 个解码步），平均验证 5 行左右。

M4 Max 128 GB，Release，`Scripts/bench-decode.py`（代码提示，贪心，512 token，取中位数）：

| 目标模型 | 普通解码 | 原生 MTP | DFlash2（4-bit 草稿） |
|---|---|---|---|
| `mlx-community/Qwen4-35B-A3B-4bit-text` | 67 tok/s | —（无 MTP 头） | 116–125 tok/s |
| `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | 46–49 tok/s | 78 tok/s | 89 tok/s |
| `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | 46 tok/s | — | 84 tok/s |

散文提示接受率低（约 22%），DFlash2 与普通解码持平（63 对 65 tok/s）。`Qwen4DFlashEndToEndTests`（`NOVA_Q4_DFLASH_E2E=1`）核对 160 token 贪心输出与普通贪心一致，两种回滚都测；bf16 块验证与逐 token 解码在第 115 个 token 附近会因并列 logit 分叉，这与原生 MTP 相同。

oQ 量化（`-oQ4e-mtp` 等）是带内置 MTP 头的完整模型，不再被当成 MTP 头包拒绝加载；它们顶层只有 tiktoken，需要在模型目录下放 `tokenizer-compat/`（`tokenizer.json` 与 4bit-text 相同）。
## Limits

- 只支持图片；视频输入没有测。
- BF16 权重（113.7 GB）没测，128 GB 机器装不下 bf16 专家。
- 原生 MTP 在 App 里是 opt-in（见上），默认关闭：散文类提示接受率低，开了反而慢；只加速代码类提示。带图请求不走 MTP。
- 进程内已与 mlx-lm 持平；App 流式比进程内慢约 5%（HTTP 流和 detokenize 开销）。
