# inkling-2-mini-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++20 and Apple Metal 4.1 inference engine and native HTTP server for Thinking Machines' official **Inkling-2-Mini**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's hybrid 4-bit floating-point (`NVFP4`) and 8-bit microscaling floating-point (`MXFP8`) Mixture-of-Experts weights and 48-visit looped transformer architecture up to the model's full native **1,048,576 (1M) token context length**, with **multi-image vision (`image_url`)** and lossless speculative decoding — auto-detecting the optional **DFlash2** block-diffusion drafter or falling back seamlessly to the model's built-in **DSpark** drafter.

## Performance at a Glance

![Inkling-2-Mini Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with **0.00 MB swap usage**:

| Workload | Stock Baseline | This Engine | Improvement / Verified Result |
| --- | ---: | ---: | --- |
| **Single-User Speed (temperature 0.0)** | 78.2 tokens/s | **162.3 median / 255.6 peak tokens/s** *(172.8 avg, 99.1% A/B)* | **2.1x faster median** |
| **Single-User Speed (temperature 0.6)** | 80.1 tokens/s | **159.4 median / 247.0 peak tokens/s** | **2.0x faster median** |
| **Thinking Mode (temperature 0.0 / 0.6)** | 94.8 / 94.2 tokens/s | **207.2 / 202.8 tokens/s** | **2.2x / 2.2x faster** |
| **Code & Verbatim File Editing** | 81.9 decode / 68.2 e2e tokens/s | **582.0 decode / 546.8 end-to-end tokens/s** | **7.1x decode / 8.0x e2e** (100% exact) |
| **4 Simultaneous Users (temperature 0.0)** | 126.8 tokens/s | **290.9–302.8 end-to-end / 460.6 combined tokens/s** | **2.4x higher throughput** |
| **64 Simultaneous Users (Distinct / Pooled)** | 156.1 e2e / 869.9 comb *(35/64 OK, queue cap 32)* | **1,681.0–2,136.9 end-to-end (up to 3,171.1 combined)** | **11x–13.7x e2e** (64/64 OK, 99.5% A/B) |
| **Cold Prompt Reading (4K / 8K / 16K)** | 3,377 / 3,376 / 3,284 tokens/s | **7,544.0 / 7,896.5 / 7,730.6 tokens/s** | **2.2x–2.3x faster** (99.9–100.1% A/B) |
| **Full Native 1M Context Ladder (62K → 977K)** | 32K cap | **6,361 → 3,659 → 2,307 → 1,378 tok/s prefill** (`85.6 → 13.3 tok/s` dec) | **4/4 Needle PASS up to 976,799 tokens** |
| **Multi-Image Vision (`image_url` + DFlash2)** | Text-only | **184.2 tok/s (10-image batch) / 216.8 tok/s (spatial split)** | **+0 ms boot / +0 GiB cold RSS** on text-only |
| **Exact Repeat Prompt Latency (4K / 16K)** | 322.1 ms / 658.0 ms | **1.57 ms / 1.73 ms** | **205x / 380x faster** |
| **Cold Start / Memory Footprint** | 17.50 s / 20.12 GB | **2.31–2.66 s / 19.43 GiB RSS (37.0 GiB phys → 89 GiB @ 1M)** | **+0.00 GiB cold delta; 0.00 MB swap** |

## What This Engine Accomplishes

- **Full Native 1,048,576 (1M) Context with Zero Cold Overhead:** Only 8 of Inkling-2-Mini's 48 visits use global attention (`32 KiB/token`); the other 40 visits stay fixed in a compact sliding-window ring. A progressive lazy global KV pool allocates only on `>32K` prompts (`64K → 262K` with 2 slots, `512K → 1M` with 1 slot), passing **4/4 Needle-in-a-Haystack checks at 61,829 / 254,189 / 510,329 / 976,799 tokens** (`1,378 tok/s` prefill and `13.3 tok/s` decode at 977K) with **`+0.00 GiB` cold RSS/physical overhead**, **`89 GiB` peak physical footprint at 1M** (even after `c64`), and **`0.00 MB` swap**.
- **Zero-Overhead Multi-Image Vision (`mm_sidecar/`):** Restores Inkling-2 vision (`image_url` data URIs, URLs, and 10+ multi-image batches, plus Anthropic base64 images) through a vendored lazy MLX vision sidecar (`mm_sidecar/`). Text-only traffic bypasses the sidecar completely (**0 ms boot delay, 0 GiB extra RSS**, untouched Metal decode loop). Multimodal prompts scatter BF16 visual embeddings after `embed_norm` directly in Metal while bypassing text-only prefix caches and keeping **DFlash2 speculative decoding** active (**216.8 tok/s** on spatial images, **184.2 tok/s** on a 10-image batch, and verified on high-resolution photos at **112–116 tok/s**).
- **High-Speed Single- and Multi-User Serving on One Mac:** Retains **99.1%** single-user T=0 speed (`172.8 tok/s` average, `255.6 tok/s` peak), **96.3–99.5%** concurrent throughput across `c4–c64` (`1,681 tok/s` at `c64`), and **99.9–100.1%** cold `4K`/`16K` prefill, while accelerating verbatim file edits to **582.0 tok/s**.
- **Drop-In Native HTTP Server:** Pure C++20 HTTP/1.1 + chunked SSE server (with 5-second `: keepalive` heartbeats for long prefills, 256 MiB body cap, HTTP 400 overflow guards, and `max_tokens` clamping) supporting OpenAI (`/v1/chat/completions`, `/v1/completions`), Anthropic (`/v1/messages`), tool calling, all 7 `reasoning_effort` levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`), and automatic runtime Metal 4.1 compilation when Xcode is absent.

## How We Achieved These Improvements

- **Direct-Gather Matrix-Accelerated Mixture-of-Experts:** Bank-conflict-free, compact threadgroup kernels gather activations directly inside Apple M5 matrix registers and fuse activation math in place, eliminating 48 GPU synchronization barriers per forward pass.
- **High-Occupancy FlashPrefill & 64-Bit Long-Context Kernels:** Shared scratch aliasing hits exact 16 KB threadgroup occupancy, GPU-side deferred convolution rollbacks replace a 24 ms CPU copy stall (`0.25 ms`), 64-bit KV offsets and 64-way split-KV attention scale cleanly to **1,048,576 tokens**, and 60-digit Q0.64 phase tables keep DFlash2/DSpark RoPE accurate to `< 3.8e-7 rad` at 1M positions.
- **Three-Tier Elastic KV Pooling (64 Compact + 4 Base 32K + Lazy 1M Global):** Keeps 4 base 32K slots ready (`19.43 GiB` cold RSS / `37.0 GiB` cold physical footprint), lazily spins up 64 compact slots in under 1 ms for high-concurrency bursts, and lazily allocates only the 8 global visits in power-of-2 tiers (`4 GiB @ 64K` → `16 GiB @ 256K/512K` → `32 GiB @ 1M`) for ultra-long prompts.
- **Zero-Cost Repeat Caching & Escalating Prompt-Lookup Decoding:** A deferred exact-repeat cache replies to repeated 4K/16K prompts in **1.57–1.73 ms**, an 8-worker bounded-LRU tokenizer pool removes multi-user prompt stalls, and direct-jump prompt-lookup decoding verifies up to 127 repeated tokens in a single GPU pass.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`) plus live upgrade qualification:

- **Golden Set Gate:** **PASS 14/14** (deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **62.1%** raw overall → **65.6%** nuanced adjusted overall (**+3.5 pts** after formatting audit; standout suites: `MMLU-Redux` **100.0%**, `MedXpertQA` **80.0%**, `AMC/AIME` **80.0%**, `GSM8K` **80.0%**).
- **1M Context, Vision & API Gate:** **4/4 Needle-in-a-Haystack PASS** (`62K`, `254K`, `510K`, `977K`), single-image + prefix non-collision + spatial split + 10-image batch + real high-res photos + Anthropic `/v1/messages` image **PASS**, structured OpenAI `tool_calls` **PASS**, HTTP 400 overflow guard **PASS**, and **7/7** `reasoning_effort` levels (`none` → `max`) **PASS**.

## Development Methodology

This engine was built and tuned using reusable AI coding-agent skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Establishes hardware memory-bandwidth and compute ceilings first, captures an honest baseline and golden outputs, gates every change with back-to-back A/B benchmarks, and qualifies the final server live over HTTP.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Questions underlying assumptions to design structural breakthroughs — direct-gather Mixture-of-Experts kernels, GPU-side deferred convolution rollback, three-tier elastic KV pools, and zero-overhead lazy vision encoding.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)** (scales automatically on 64–256 GB Macs via `--max-ctx`).
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 and Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for isolated Python environments.

### Download Weights

This repository contains engine code only. Download the official target weights (including the built-in DSpark drafter) and optionally the 4-bit DFlash2 drafter:

```bash
# 1. Official target model + built-in DSpark drafter
hf download thinking-machines/Inkling-2-Mini \
  --local-dir "$HOME/models/thinking-machines/Inkling-2-Mini"

# 2. Optional: 4-bit DFlash2 drafter + 32K vocabulary shortlist (auto-detected)
hf download grant-ai/Inkling-2-Mini-EXL3-Liberated \
  --include "dflash2/*" \
  --local-dir "$HOME/models/thinking-machines/Inkling-2-Mini"
```

*(Original DFlash2 checkpoint: [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2).)*

### Build & Run

```bash
# 1. Build the Metal 4.1 shader library, native C++ HTTP server, shared library, and test binary
make -j8 all

# 2. Create an isolated Python environment for the prompt tokenizer helper
uv venv .venv
uv pip install -e .

# 3. Optional: install the vendored lazy MLX vision sidecar for multi-image vision support
(cd mm_sidecar && uv sync)

# 4. Start the background server (default port 8001; auto-detects DFlash2 & 1M ctx on >=256 GB Macs)
./start.sh start --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini" --port 8001

# Manage the server (optional flags: --max-ctx 1048576, --dflash2-dir <path>, --no-dflash2)
./start.sh run --port 8001
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`, text or `image_url`):**

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Write fast-doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**Anthropic Messages (`/v1/messages`, text or base64 `image`):**

```bash
curl -s http://127.0.0.1:8001/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain virtual memory and TLBs briefly."}]
  }'
```

## Credits & Acknowledgements

This engine builds directly on open weights, research, and engineering shared by the Apple Silicon and speculative-decoding community:

- **Apoorv Saxena (`@apoorvumang`, [`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)):** Prompt-lookup n-gram suffix matching foundation behind our escalating verbatim-edit acceleration.
- **Tri Dao (`@tri_dao`, [`Dao-AILab/flash-attention`](https://github.com/Dao-AILab/flash-attention), [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)):** FlashAttention-2 online-softmax tiling foundation for our compact Metal 4.1 FlashPrefill kernels.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)) & Charlie Chen et al. ([arXiv:2302.01318](https://arxiv.org/abs/2302.01318)):** Mathematically lossless stochastic speculative decoding and residual resampling.
- **`@LazyLocalLLM`, `@u1tra_instinct`, and `@ashxhart`:** Padded bank-conflict-free matrix tiling and software-pipelined weight prefetching inspiring our prefill and direct-gather Mixture-of-Experts kernels.
- **`dleonard00` Sibling Bare-Metal Metal 4.1 Engines ([`nemochonk-metal`](https://github.com/dleonard00/nemochonk-metal), [`qwen4-metal`](https://github.com/dleonard00/qwen4-metal), [`mimo-flash-metal`](https://github.com/dleonard00/mimo-flash-metal), [`inkling-2-small-metal`](https://github.com/dleonard00/inkling-2-small-metal)):** Cross-pollinated direct-gather Mixture-of-Experts, parallel tokenizer pools, compact FlashPrefill, shared-memory verification attention, and deferred repeat caching.
- **`bleugreen` / `jundot` ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203)):** Zero-extra-memory GPU batched Top-K sampling design.
- **`@youssofal` / `@haxlys_JH` (MTPLX `v3.1.0` — [X post](https://x.com/haxlys_JH/status/2132417155832611180), [`incoai/splash`](https://github.com/incoai/splash)):** Neutral-default sampling fast-path recognition and counterbalanced benchmarking methodology.
- **`incoai` / `z-lab` ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)):** Original Block-8 DFlash2 drafter architecture and weights.
- **`@grantoverton` ([X post](https://x.com/grantoverton/status/2127855259871740181), [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated), [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr)):** 4-bit DFlash2 drafter checkpoint, 32K vocabulary shortlist, and TensorFold Metal reference architecture.
- **`@CerebralCoding_`, `@ddalcu`, and `@ivanfioravanti` ([`@CerebralCoding_` X post](https://x.com/CerebralCoding_/status/2126230441187213370), [`@ddalcu` X post](https://x.com/ddalcu/status/2126119551980949820), [`ddalcu/mlx-serve v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4) PRs `#1331`, `#1337`, `#1338`, [`github.com/CerebralCoding`](https://github.com/CerebralCoding)):** M5 Ultra DFlash2 benchmarks, grouped Mixture-of-Experts tuning, and far-past attention optimization.
- **`@VTX_727` ([X post](https://x.com/VTX_727/status/2129959061118468563)):** Metal barrier-wave elimination insights for Inkling-2-Mini's 48-visit looped transformer.
- **Optimization Methodology Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
