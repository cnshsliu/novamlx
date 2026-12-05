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
- `block_inject_weight` 并进了 `input_mix_weight_down` 的最后 `hc_count` 行，加载时拆回来。
- n-gram 哈希常量不在检查点里，从 config 重建。

上游 chat template 里有 `for message in messages + [none]` 和 `for call in … or []`，swift-jinja 2.3.5 解析不了（`for … in` 后只接受 filter 表达式，`call` 是保留字）。NovaMLX 按 `qwen_Qwen4MoeForConditionalGeneration` 换成内置的 `qwen4_moe.jinja`，只加了括号、改了循环变量名。

## How to try

可以从 ModelScope 下载：先用 `https://modelscope.cn/api/v1/models/mlx-community/Qwen4-35B-A3B-4bit-text/repo/files?Recursive=true` 列出文件，再把每个 `https://modelscope.cn/models/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/master/<path>` 交给 `aria2c -i <list> -x 16 -s 16 -j 4 -c`。

放进模型目录后加载，然后对话。思考由模板控制：默认 `reasoning_effort` 为 high；`chat_template_kwargs: {"enable_thinking": false}` 关闭思考。

## Measurements

M4 Max 128 GB，模型在 USB 外置盘 `/Volumes/WD`：

- 加载 493–651 s（大部分是从 USB 读 31 GB）。
- 解码约 5.3 tok/s（短提示、128–300 token，thinking 开关都一样），TTFT 约 0.5 s。对 A3B 来说偏慢，原因还没查。

## Limits

- 只有文本。`mlx-community/Qwen4-35B-A3B-4bit`（带视觉）和 `Qwen/Qwen4-35B-A3B`（BF16 / FP8）还没测。
- 不加载 MTP，没有原生推测解码。
- 解码速度未调优。
