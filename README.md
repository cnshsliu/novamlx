<p align="center">
  <img src="docs/logo.png" alt="NovaMLX" width="120">
</p>

<h1 align="center">NovaMLX</h1>

<p align="center"><strong>The blazing fast pure-Swift LLM/VLM server for Apple Silicon.<br>Powered by NovaMLX-TIE — run models larger than unified memory.<br>No Python. No cloud. No limits.</strong></p>

<p align="center">
Run 50+ model families — Llama, Qwen, Gemma, DeepSeek-V4-Pro (779GB!), Mistral — natively on your Mac.<br>
100% Swift. Zero Python dependencies. OpenAI & Anthropic compatible. Native menu bar app.<br>
<em>First Mac-native runtime with MoE-aware SSD streaming — beat llama.cpp's kernel panics on big MoE models.</em>
</p>

<p align="center">
<img src="https://img.shields.io/badge/macOS-15%2B-blue" alt="macOS 15+">
<img src="https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4-green" alt="Apple Silicon">
<img src="https://img.shields.io/badge/Swift-6.0-orange" alt="Swift 6.0">
<img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0">
<img src="https://img.shields.io/badge/NovaMLX--TIE-SSD%20Streaming-red" alt="NovaMLX-TIE">
</p>

### Quick install

```bash
brew tap cnshsliu/novamlx && brew install novamlx
```

Or grab the signed + notarized DMG directly — [NovaMLX-1.9.0-arm64.dmg](https://github.com/cnshsliu/novamlx/releases/download/v1.9.0/NovaMLX-1.9.0-arm64.dmg) ([all releases](https://github.com/cnshsliu/novamlx/releases)).

```bash
# then, a local model in two commands (server: http://localhost:6590)
nova download RecursiveSI/flint-int4   # 40B agent model, ~23 GB int4
nova load RecursiveSI/flint-int4       # OpenAI/Anthropic-compatible API on your Mac
```

Point OpenCode, Codex, or any OpenAI-API client at `http://localhost:6590/v1` — a fully local agent stack on one machine. See [Flint on NovaMLX](docs/features/flint.md).

---

## Features

Per-feature docs, one page each: **[Feature index](docs/features/README.md)**（中文正文，英文标题）.

- [Inference engine](docs/features/inference-engine.md) — local MLX inference on Apple Silicon
- [NovaMLX-TIE](docs/features/tie.md) — models larger than unified memory
- [Continuous batching](docs/features/continuous-batching.md), [speculative decoding](docs/features/speculative-decoding.md), and [distributed inference](docs/features/distributed-inference.md)
- [TurboQuant KV](docs/features/turboquant-kv.md) and [prefix KV cache](docs/features/kv-cache.md)
- [OpenAI, Anthropic, and Responses](docs/features/api-compatibility.md)
- [Tokenhub](docs/features/tokenhub.md) and [load balancers](docs/features/load-balancers.md)
- [Image generation](docs/features/image-generation.md) and [image matting](docs/features/matting.md) — T2I plus BiRefNet background removal
- [Menu bar app](docs/features/menu-bar.md)
- [Nemotron 3.5 Bolt text](docs/features/nemotron-bolt-text.md) — preview, text only
- [GLM-5.3-Flash text](docs/features/glm-5-3-flash.md) — preview, text only; 128 GB loads hybrid 2-bit and swaps on decode, 4-bit needs 256 GB to load

---

## 🚀 NovaMLX-TIE: Run Models Larger Than RAM

**NovaMLX-TIE** (Tiered Inference Engine) is a Mac-native SSD streaming architecture that lets you run models bigger than your unified memory — **the only path to run 141GB DeepSeek-V4-Flash-4bit or 779GB V4-Pro on a 128GB Mac**. Feature page: [NovaMLX-TIE](docs/features/tie.md).

### Why TIE is unique

| | ollama / oMLX / llama.cpp | **NovaMLX-TIE** |
|---|---|---|
| Weight residency | OS page cache (MoE-blind) | **3-tier explicit: wired / LRU / SSD mmap** |
| MoE awareness | None — evicts hot experts as readily as cold | **Router-driven prefetch + per-expert LRU** |
| Load memory | Full model in RAM | **0MB delta** (tier0 only, ~700MB for 4.3GB model) |
| Runtime overhead | n/a | **~2%** vs eager (byte-identical output) |
| Models > unified memory | Kernel panics on MoE | **Runs** |

### What it does

- **Universal**: hooks on `SwitchLinear` + `Linear` (the universal MoE + dense primitives) — any of ~25 mlx-swift-lm model classes works automatically, zero per-model code
- **Both strategies**: dense (`.layer`) for Llama/Mistral/Gemma/Phi/Qwen-dense, MoE (`.expert`) for V4/Bailing/Qwen3-MoE/PhiMoE/DeepseekV3
- **Transparent**: convert a downloaded model in place with the built-in Swift converter (Models page → Convert to TIE, or the admin API below), then load normally — no API changes
- **Production-validated**: live worker process, 252 lazy QuantizedLinear loads via sync hooks, byte-identical output vs eager baseline

### Quick conversion

```bash
curl -X POST http://127.0.0.1:6591/admin/models/tie/convert \
  -H "Authorization: Bearer $NOVA_API_KEY" -H "Content-Type: application/json" \
  -d '{"modelId":"org/YourModel-4bit"}'
```

Unload the model first. Conversion writes `tier0.safetensors`, `tie-shards/` and `tier-manifest.json` into the model directory and moves the original shards to `source-shards/` (Remove TIE restores them). NovaMLX detects `tier-manifest.json` and activates TIE automatically. Models larger than the GPU budget are converted automatically on load.

📖 **Full architecture**: see the design plan in `/Volumes/WD/claude-data/plans/mac-ollama-omlx-bubbly-raccoon.md` (or `project-novamlx-tie.md` in the dev memory).

---

## Install

**Option 1: Homebrew** (recommended)

```bash
brew tap cnshsliu/novamlx
brew install novamlx
brew services start novamlx
```

**Option 2: Download DMG**

Go to [Releases](https://github.com/cnshsliu/novamlx/releases) and download the latest `NovaMLX-X.X.X-arm64.dmg`:

1. Open the `.dmg` file
2. Drag **NovaMLX** to your **Applications** folder
3. Launch NovaMLX — the menu bar icon appears and the server starts on `localhost:6590`

**Option 3: Build from source**

```bash
git clone https://github.com/cnshsliu/novamlx.git
cd novamlx
./build.sh -c release
```

> Requires macOS 15 (Sequoia), Apple Silicon, and Xcode 16+.

---

## Quick Start

### 1. Start the server

Launch **NovaMLX** from your Applications folder (or Spotlight).

A **menu bar icon** appears. The server runs on `localhost:6590`.

### 2. (Optional) Add `nova` CLI to your PATH

The `nova` CLI is bundled inside the app. Symlink it for easy access:

```bash
sudo ln -s /Applications/NovaMLX.app/Contents/MacOS/nova /usr/local/bin/nova
```

### 3. Download a model

```bash
nova download mlx-community/Qwen3.5-9B-OptiQ-4bit
```

### 4. Load it

```bash
nova load mlx-community/Qwen3.5-9B-OptiQ-4bit
```

### 5. Use it

```bash
# Interactive chat
nova chat

# Or via API
curl http://localhost:6590/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mlx-community/Qwen3.5-9B-OptiQ-4bit", \
       "messages":[{"role":"user","content":"Write a haiku about coding."}]}'
```

That's it. You're running an LLM locally.

---

## Use with Your Tools

NovaMLX is fully OpenAI API compatible. Point any tool at `http://localhost:6590/v1`.

### Claude Code

```bash
ANTHROPIC_BASE_URL=http://localhost:6590/v1 \
ANTHROPIC_API_KEY=unused \
claude
```

Or in your shell profile:

```bash
export ANTHROPIC_BASE_URL=http://localhost:6590/v1
export ANTHROPIC_API_KEY=unused
```

### OpenCode

Add to your opencode config (`~/.config/opencode/config.json`):

```json
{
  "provider": {
    "name": "openai",
    "baseURL": "http://localhost:6590/v1",
    "apiKey": "unused",
    "models": {
      "default": "mlx-community/Qwen3.5-9B-OptiQ-4bit"
    }
  }
}
```

### Agent Context Scaling (automatic)

When using local models with AI coding agents (Claude Code, OpenCode, OpenClaw, Hermes), the model's context window is often smaller than Anthropic's 200K. NovaMLX **auto-detects** agent tools from their HTTP headers and scales reported token counts so that auto-compact triggers at the right time — before your local model runs out of context. Normal chat clients (curl, Python SDK, web UI) always get real token counts.

**No setup needed.** Detection is automatic via `Anthropic-Version` header (Claude Code) or `User-Agent` substring matching (OpenCode, OpenClaw, Hermes).

Set `contextScalingTarget` in `~/.nova/config.json` to enable:

```json
{
  "server": {
    "host": "127.0.0.1",
    "port": 6590,
    "adminPort": 6591,
    "apiKeys": [],
    "contextScalingTarget": 200000
  }
}
```

If your model has a 128K context window and `contextScalingTarget` is 200000, token counts are scaled by `200000 / 128000 = 1.56×` — but **only for detected agent tools**. If `contextScalingTarget` is omitted, no scaling occurs (default).

> **How it works:** Claude Code and other agents auto-compact conversation history at ~80% of what they believe the context window to be. By scaling the usage numbers, NovaMLX ensures that 80% of the virtual window maps to the actual limit of your local model, preventing context overflow errors.

### Cursor

Settings → Models → OpenAI API Compatible:

| Field    | Value                                           |
| -------- | ----------------------------------------------- |
| Base URL | `http://localhost:6590/v1`                      |
| API Key  | `unused`                                        |
| Model ID | `mlx-community/Qwen3.5-9B-OptiQ-4bit` |

### Continue.dev

Add to `~/.continue/config.json`:

```json
{
  "models": [
    {
      "title": "NovaMLX Local",
      "provider": "openai",
      "apiBase": "http://localhost:6590/v1",
      "apiKey": "unused",
      "model": "mlx-community/Qwen3.5-9B-OptiQ-4bit"
    }
  ]
}
```

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:6590/v1", api_key="unused")

response = client.chat.completions.create(
    model="mlx-community/Qwen3.5-9B-OptiQ-4bit",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### Python (Anthropic SDK)

```python
import anthropic

client = anthropic.Anthropic(base_url="http://localhost:6590", api_key="unused")
response = client.messages.create(
    model="mlx-community/Qwen3.5-9B-OptiQ-4bit",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.content[0].text)
```

### cURL / Any HTTP Client

```bash
# Chat
curl http://localhost:6590/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Hi"}]}'

# Streaming
curl http://localhost:6590/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"Hi"}],"stream":true}'

# Embeddings
curl http://localhost:6590/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"my-embed-model","input":"Hello world"}'
```

---

## Managing Models with `nova`

The `nova` CLI lets you manage everything from the terminal:

```bash
# Browse / search the verified catalog
nova search "qwen 3.5"

# Download (catalog models only by default)
nova download mlx-community/Qwen3.5-9B-OptiQ-4bit

# Load into memory
nova load mlx-community/Qwen3.5-9B-OptiQ-4bit

# List loaded models
nova models

# Unload (free memory)
nova unload mlx-community/Qwen3.5-9B-OptiQ-4bit

# Delete downloaded files
nova delete mlx-community/Qwen3.5-9B-OptiQ-4bit

# Chat interactively
nova chat

# Server status & GPU memory
nova status
```

### KV Quantization (TurboQuant)

Compress the KV cache to serve longer contexts:

```bash
# Enable 4-bit KV quantization (recommended)
nova turboquant my-model 4

# Enable 2-bit (maximum compression)
nova turboquant my-model 2

# Disable
nova turboquant my-model off

# Check status
nova turboquant
```

### Other Commands

```bash
# Sessions
nova sessions              # List active sessions
nova sessions delete ID    # Delete a session

# Cache
nova cache my-model        # Show cache stats
nova cache my-model clear  # Clear cache

# LoRA adapters
nova adapters              # List loaded adapters
nova adapters load /path/to/adapter
nova adapters unload my-adapter

# Benchmark
nova bench start my-model  # Run performance benchmark
nova bench status          # Check benchmark progress
```

---

## Managing via GUI

### macOS Menu Bar App

When you start `NovaMLX`, a menu bar icon appears showing:

- Server status (running/stopped)
- Loaded models
- GPU memory usage
- Active requests
- Tokens per second

Click the icon to open the **Dashboard** window for detailed monitoring.

---

## What Can NovaMLX Do?

The full list is the [feature index](docs/features/README.md). The snippets below are short ways to call a few of those features.

### 50+ Model Architectures

See [model architectures](docs/features/model-architectures.md).

Runs Llama 3, Qwen 2/2.5/3, Gemma 2/3, Phi 3.5/4, Mistral, Mixtral, DeepSeek, StarCoder2, and many more SafeTensors architectures. Downloads come from the verified catalog by default; enable **Download Models → Allow unverified downloads** for arbitrary HuggingFace URLs.

### Vision (VLM)

See [vision](docs/features/vision.md). Send images with your messages — supports Qwen2-VL, Gemma3, LLaVA, Phi-3-Vision, Pixtral, Molmo, and others:

```python
response = client.chat.completions.create(
    model="lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What's in this image?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}}
        ]
    }]
)
```

### Structured Output

See [structured output](docs/features/structured-output.md). Force the model to output valid JSON matching your schema:

```python
response = client.chat.completions.create(
    model="my-model",
    messages=[{"role": "user", "content": "Who won the 2022 World Cup?"}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {
                    "winner": {"type": "string"},
                    "score": {"type": "string"}
                },
                "required": ["winner", "score"]
            }
        }
    }
)
# Returns: {"winner": "Argentina", "score": "3-3 (4-2 pens)"}
```

Also supports: JSON mode, Regex patterns, and GBNF grammars.

### Tool Calling

See [tool calling](docs/features/tool-calling.md). Automatic tool call detection across 7 format families — works with any model without fine-tuning.

### Embeddings & Reranking

See [embeddings and reranking](docs/features/embeddings-rerank.md).

```bash
# Embeddings for RAG/semantic search
curl http://localhost:6590/v1/embeddings \
  -d '{"model":"my-embed-model","input":"Hello world"}'

# Rerank documents
curl http://localhost:6590/v1/rerank \
  -d '{"model":"my-reranker","query":"What is MLX?","documents":["doc1","doc2"]}'
```

### Audio (STT/TTS)

See [audio](docs/features/audio.md).

Uses Apple's built-in on-device speech recognition and synthesis:

```bash
# Speech-to-text
curl http://localhost:6590/v1/audio/transcriptions -F "file=@recording.wav"

# Text-to-speech
curl http://localhost:6590/v1/audio/speech \
  -d '{"model":"tts","input":"Hello!","voice":"Samantha"}'
```

### Both OpenAI and Anthropic APIs

See [API compatibility](docs/features/api-compatibility.md). Same server, both APIs:

| API                | Endpoint                    |
| ------------------ | --------------------------- |
| OpenAI Chat        | `POST /v1/chat/completions` |
| OpenAI Completions | `POST /v1/completions`      |
| OpenAI Responses   | `POST /v1/responses`        |
| OpenAI Embeddings  | `POST /v1/embeddings`       |
| Anthropic Messages | `POST /v1/messages`         |

### Agent-Aware Token Scaling

Automatically detects AI coding agents (Claude Code, OpenCode, OpenClaw, Hermes) from request headers and scales reported token counts so auto-compact triggers at the right time for local model context windows. Normal chat clients get real token counts — no configuration needed. [See details →](#agent-context-scaling-automatic)

---

## Supported Models

Supported means an exact weight id (`org/repo`) from the NovaMLX catalog, the same string as `nova download <id>`. A repo with a similar name can fail to load when the id differs.

The full list (size, quant, status, minimum memory) is **[Supported models](docs/features/supported-models.md)**.

A few catalog entries:

| Model                  | Size    | Download Command                                                          |
| ---------------------- | ------- | ------------------------------------------------------------------------- |
| Gemma-4-12B            | ~7 GB   | `nova download mlx-community/gemma-4-12B-it-OptiQ-4bit`                   |
| Qwen3.5-9B             | ~5 GB   | `nova download mlx-community/Qwen3.5-9B-OptiQ-4bit`                       |
| Qwen3-VL-4B            | ~2.5 GB | `nova download lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit`          |
| Whisper-Large-V3-Turbo | 0.8 GB  | `nova download mlx-community/whisper-large-v3-turbo`                      |
| Dots.TTS               | 4.0 GB  | `nova download smcleod/dots.tts-soar-mlx`                                 |
| FLUX.2-klein-4B        | ~16 GB  | `nova download black-forest-labs/FLUX.2-klein-4B`                         |
| MOSS-Image-SFT         | ~27 GB  | `nova download OpenMOSS-Team/MOSS-Image-SFT`                              |

Search the catalog with `nova search "your model name"`. The download-page Mirror setting (Official, ModelScope, or a custom endpoint) uses that same id. For models outside the catalog, enable **Download Models → Allow unverified downloads**.

---

## Configuration

### Environment Variables

```bash
# API authentication (optional — no auth when empty)
export NOVAMLX_API_KEYS='["sk-your-key"]'
```

### Per-Model Settings

```bash
# Via API
curl -X PUT http://localhost:6591/admin/models/my-model/settings \
  -d '{"temperature": 0.7, "max_context_window": 8192, "kv_bits": 4}'
```

### Config File

`~/.config/opencode/config.json`:

```json
{
  "host": "127.0.0.1",
  "port": 6590,
  "adminPort": 6591,
  "apiKeys": []
}
```

### Cloud Providers (TokenHub)

NovaMLX supports routing requests to cloud API providers (OpenAI, Anthropic, Groq, etc.) for models you don't have locally. Access via the **TokenHub** tab in the menu bar GUI.

#### tknet.ai Integration

NovaMLX integrates with **tknet.ai** for automatic nova model discovery and provider provisioning:

1. **Configure API Key**:
   - Open Settings → tknet.ai section
   - Enter your tknet.ai API Key (format: `sk-xxxxx`)
   - Click "Verify & Fetch Models"

2. **Auto-Provisioning**:
   - Nova providers (tagged with ⭐) are automatically created for each nova-tagged model
   - Providers inherit API Key from Settings (not stored per-provider)
   - On app launch, nova providers sync with tknet.ai model catalog

3. **Provider Features**:
   - **AWS-style masking**: API keys display as `sk-a...456` (first 4 + ... + last 3)
   - **Visibility toggle**: Eye icon to show/hide API keys in edit form
   - **Managed protection**: Nova providers cannot be deleted or have their endpoints modified
   - **Unlimited slots**: Valid tknet.ai API Key unlocks unlimited third-party provider slots (vs 3 for free users)

4. **Usage**:
   ```bash
   # Use tknet provider via CLI (prefix: tknet:)
   nova chat --model tknet:deepseek-v4-flash

   # Or via API
   curl http://localhost:6590/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"tknet:deepseek-v4-flash","messages":[{"role":"user","content":"Hello!"}]}'
   ```

#### Manual Provider Configuration

Add custom providers directly in TokenHub:

| Field    | Example                              |
| -------- | ------------------------------------ |
| Name     | `my-openai`                          |
| Endpoint | `https://api.openai.com/v1`         |
| API Key  | `sk-...`                             |
| Model    | `gpt-4o`                             |

Use provider catalog presets for popular services (OpenAI, Anthropic, Groq, Together, Fireworks, Mistral, DeepSeek, OpenRouter, Gemini, xAI, DashScope, GLM).

---

## Tknet Peer

Tknet Peer is the local gateway in front of one or more inference servers. Clients send a **pool** name. The peer picks a member. This repository builds the Mac menu-bar app, `dist/TknetPeer.app`. The library and the `tknet-peer` CLI are the private repository `git@github.com:cnshsliu/tknet-peer.git`, pinned at `0.2.0`.

```bash
swift build -c release --product TknetPeerApp
```

Clone that repository to build the CLI. Linux uses the CLI. The menu-bar app keeps connection keys and member keys in the login Keychain and mirrors them to `~/.config/tknet-peer/secrets`, which the CLI still reads. The Account tab claims the token factory and shows earnings.

Design: `docs/superpowers/specs/2026-10-11-tknet-peer-gateway-design.md`.

---

## Requirements

- **macOS 15.0** (Sequoia) or later
- **Apple Silicon** Mac (M1, M2, M3, M4)
- **16 GB RAM** recommended (8 GB works for smaller models)

---

## For Developers

See [DEVELOPMENT.md](DEVELOPMENT.md) for:

- Architecture overview (11-module design)
- Building from source
- Running tests
- Creating releases
- API reference (all 40+ endpoints)

---

## License

[Apache License 2.0](LICENSE)

Copyright © 2026 深圳市数字流动软件有限公司 (Shenzhen Digital Flow Software Co., Ltd.)
