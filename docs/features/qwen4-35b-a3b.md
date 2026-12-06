# Qwen4-35B-A3B (text)

**Pitch:** Text-only Qwen4-35B-A3B (`qwen4_moe`) on Apple Silicon: a 4-bit pack that loads in about 30 GB of unified memory, with thinking on or off.

在 Apple Silicon 上按文本 LLM 加载 Qwen4-35B-A3B。`model_type` 为 `qwen4_moe`（文本配置 `qwen4_moe_text`）。目录状态是 preview：输出正确，解码速度还没有调优。

## Who it is for

已经在 Mac 上用 NovaMLX 跑本地模型，想试 Qwen4 第一款 MoE 的人。不需要看图或看视频；视觉塔和 MTP 头这次都不加载。

## What it does

transformers 的 `Qwen4Moe*` 类都直接继承 `Qwen4Exp*`，所以 NovaMLX 复用 Qwen3.8-Flash-Next 的 `qwen4_exp` 实现（GatedDeltaNet + QSA 稀疏注意力、mHC 超连接、256 专家每 token 8 个加共享专家、第 2 层的 n-gram PLE），只是配置值不同：hidden 2048、40 层、`hc_lowrank` 256。

| 仓库 | 磁盘 | 统一内存（实测） |
|------|------|------------------|
| `mlx-community/Qwen4-35B-A3B-4bit-text` | 31.3 GB（7 个 safetensors） | 加载后 MLX active 29,817 MB |

这份是 mlx-lm 转换的，权重布局与 HF / mlx-vlm 不同，`sanitize` 会自动识别并转换：

- n-gram 表按 head 一张（`ngram_embedding.<h>`，共 16 张、每张约 1,000 万行的素数长度），不是等分的 `shard_N`。
- `1 + w` 的 norm 已折叠进权重（`linear_attn.norm` 除外），加载时减回 1。
- `block_inject_weight` 并进了 `input_mix_weight_down` 的最后 `hc_count` 行，加载时保持合并（解码时一次矩阵乘同时算出两者）。
- n-gram 哈希常量不在检查点里，从 config 重建。

上游 chat template 里有 `for message in messages + [none]` 和 `for call in … or []`，swift-jinja 2.3.5 解析不了（`for … in` 后只接受 filter 表达式，`call` 是保留字）。NovaMLX 按 `qwen_Qwen4MoeForConditionalGeneration` 换成内置的 `qwen4_moe.jinja`，只加了括号、改了循环变量名。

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

## Limits

- 只有文本。`mlx-community/Qwen4-35B-A3B-4bit`（带视觉）和 `Qwen/Qwen4-35B-A3B`（BF16 / FP8）还没测。
- 不加载 MTP，没有原生推测解码。
- 进程内已与 mlx-lm 持平；App 流式比进程内慢约 5%（HTTP 流和 detokenize 开销）。
