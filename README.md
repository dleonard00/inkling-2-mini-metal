# inkling-2-mini-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++ and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for Thinking Machines' official **Inkling-2-Mini**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model's hybrid 4-bit floating-point (`NVFP4`) and 8-bit microscaling floating-point (`MXFP8`) Mixture-of-Experts weights and 48-visit looped transformer architecture with lossless speculative decoding — auto-detecting the optional **DFlash2** (a lightweight block-diffusion draft model) or falling back seamlessly to the model's built-in **DSpark** drafter.

## Performance at a Glance

![Inkling-2-Mini Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with zero swap usage:

| Workload | Stock Baseline | This Engine | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (temperature 0.0)** | 78.2 tokens/s | **162.3 median / 253.3 peak tokens/s** | **2.1x faster median** |
| **Single-User Speed (temperature 0.6)** | 80.1 tokens/s | **159.4 median / 247.0 peak tokens/s** | **2.0x faster median** |
| **Thinking Mode (temperature 0.0 / 0.6)** | 94.8 / 94.2 tokens/s | **207.2 / 202.8 tokens/s** | **2.2x / 2.2x faster** |
| **Code & Verbatim File Editing** | 81.9 decode / 68.2 e2e tokens/s | **582.0 decode / 546.8 end-to-end tokens/s** | **7.1x decode / 8.0x e2e** (100% exact) |
| **4 Simultaneous Users (temperature 0.0)** | 126.8 tokens/s | **302.8 end-to-end / 460.6 combined tokens/s** | **2.4x higher throughput** |
| **64 Simultaneous Users (Distinct / Pooled)** | 156.1 e2e / 869.9 comb *(35/64 OK, queue cap 32)* | **1,728.8 / 2,136.9 end-to-end (up to 3,171.1 combined)** | **11.1x–13.7x e2e / 3.6x comb** (64/64 OK) |
| **Long-Prompt Reading (4K / 8K / 16K Cold)** | 3,377 / 3,376 / 3,284 tokens/s | **7,554.5 / 7,896.5 / 7,696.0 tokens/s** | **2.2x / 2.3x / 2.3x faster**; 3/3 16K recall |
| **Exact Repeat Prompt Latency (4K / 16K)** | 322.1 ms / 658.0 ms | **1.57 ms / 1.73 ms** | **205x / 380x faster** |
| **Cold Start / Peak Memory Usage** | 17.50 s / 20.12 GB | **2.31 s / 19.89 GB (0 MB swap)** | **7.6x faster start; lower RAM** |

## What This Engine Accomplishes

- **High-Speed Single- and Multi-User Serving on One Mac:** Scales smoothly from **162.3 tokens/s** median (**253.3 tokens/s** peak) for one user up to **2,136.9 tokens/s** end-to-end (**3,171.1 tokens/s** combined decode) across 64 simultaneous users inside **19.89 GB** of memory with **0 MB swap** and **zero GPU errors**.
- **Mathematically Lossless Speculative & Edit Acceleration:** Delivers **100% identical output** across standard decoding, DFlash2 / DSpark speculative decoding, and escalating prompt-lookup decoding — accelerating verbatim file edits to **582.0 tokens/s**.
- **Instant Warm Prompts & Fast 16K Reading:** Processes cold 8K and 16K prompts at **7,696–7,897 tokens/s** (passing 3/3 cold 16K Needle-in-a-Haystack tests) and answers exact repeated 4K/16K prompts in **1.57–1.73 ms**.
- **Drop-In Native HTTP Server:** Replaces Python on the hot serving path with a native C++ HTTP server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) streaming and non-streaming APIs, tool calling, thinking blocks, and automatic runtime Metal 4.1 compilation when Xcode is absent.

## How We Achieved These Improvements

- **Direct-Gather Matrix-Accelerated Mixture-of-Experts:** We replaced multi-pass gather-and-compute expert routing with bank-conflict-free, compact threadgroup kernels that gather activations directly inside Apple M5 matrix registers and fuse activation math in place. Eliminating intermediate gather passes cut 48 GPU synchronization barriers per forward pass and lifted both 64-user throughput and 8K prompt reading dramatically.
- **High-Occupancy FlashPrefill & Looped-Transformer Fusion:** Inkling-2-Mini runs 48 transformer visits per token, making GPU barrier overhead critical. By aliasing shared scratch buffers to hit exact 16 KB threadgroup occupancy, eliminating register spills in 16-bit matrix layers, and fusing short-convolution rollbacks on the GPU (cutting a 24 ms CPU copy stall down to **0.25 ms**), cold prompt reading climbs to **7,896.5 tokens/s** (8K).
- **Elastic Dual-Pool 64-User Batching & Smart Speculative Packing:** The engine keeps 4 long-context memory slots ready alongside a compact on-demand 64-slot pool that allocates in under a millisecond during traffic bursts. A per-stream marginal-gain packer dynamically chooses how many speculative tokens each active user should verify in parallel, maximizing combined GPU efficiency without sacrificing output accuracy.
- **Zero-Cost Repeat Caching & Escalating Prompt-Lookup Decoding:** A deferred exact-repeat cache captures conversation state after the first token is sent so repeated prompts reply in **1.57–1.73 ms**, while an 8-worker parallel tokenizer pool with a two-level prefix cache cuts multi-user startup latency by up to **31%**. For code and document editing, direct-jump prompt-lookup decoding verifies up to 127 repeated tokens in a single GPU pass.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **62.1%** raw overall → **65.6%** nuanced adjusted overall (**+3.5 pts** after spirit-of-the-test formatting audit; 24 `answer_in_thinking` items on `ARC-AGI`/`AMC/AIME`).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `MedXpertQA` **80.0%**, `AMC/AIME` **80.0%**, `GSM8K` **80.0%** (`Multilingual MMLU` 70.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow rather than ad-hoc edits. We combined two open-source skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Establishes hardware memory-bandwidth and compute ceilings first, captures an honest baseline and golden accuracy outputs, gates every change with noise-controlled A/B benchmarks, and qualifies the final server end-to-end over live HTTP.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Steps back once incremental optimizations plateau to question underlying assumptions and design structural breakthroughs — such as direct-gather Mixture-of-Experts kernels, GPU-side deferred convolution rollback, elastic dual-pool memory allocation, and heterogeneous per-stream speculative batch packing.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 991 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (C++20 compiler and runtime Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ environment.

### Download Weights

This repository contains engine code only. Download the official target weights (which include the built-in DSpark drafter) and optionally the 4-bit DFlash2 drafter (auto-detected when placed in `<model_dir>/dflash2` or passed via `--dflash2-dir`):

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

# 2. Create an isolated Python environment with uv (used by the tokenizer helper / optional Python fallback)
uv venv .venv
uv pip install -e .

# 3. Start the background server (default port 8001; auto-detects DFlash2)
./start.sh start --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini" --port 8001

# Manage the server (or pass --dflash2-dir <path> / --no-dflash2)
./start.sh run --port 8001
./start.sh status
./start.sh restart
./start.sh stop
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`):**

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

**Anthropic Messages (`/v1/messages`):**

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
