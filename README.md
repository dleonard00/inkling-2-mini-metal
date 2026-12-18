# inkling-2-mini-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for official **`thinking-machines/Inkling-2-Mini`** (hybrid NVFP4 + MXFP8 MoE + Looped Transformer) with native **Block-8 DSpark** speculative decoding, **Adaptive Multi-Branch Speculative Trees**, **Bayes-Optimal Verify Depth Pruning**, and **Zero-Copy Prefix Caching**.

> **Headline Verified Results (Move 37 Round 3 Engine, 100% Lossless Speculative Decoding, 128/128 AR vs DSpark Exact Parity, 0.0 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Verified R2 Gate + R3 Kernel Port):** **146.8 tok/s** median `c1` (`T=0.0`, peak **188.7 tok/s**), **130.5 tok/s** `c1` (`T=0.6`), **170.9 tok/s** thinking mode, **244.6 tok/s** `c4` agg E2E (**346.4 tok/s** sum decode), **5,819 tok/s** 4K cold prefill (**89.7 ms** warm TTFT), **6,075 tok/s** 16K cold prefill (**3/3 Needle PASS**, **113.3 ms** warm TTFT), **18.96 GiB** peak RSS.
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R3 Winner):** **122.9 tok/s** median `c1` (`T=0.0`, peak **150.6 tok/s** — **+57.1%** over Control 0), **115.3 tok/s** `c1` (`T=0.6`), **135.9 tok/s** thinking mode, **191.6 tok/s** `c4` agg E2E (**269.6 tok/s** sum decode), **2,507 tok/s** 4K cold prefill (**117.0 ms** warm TTFT), **2,455 tok/s** 16K cold prefill (**3/3 Needle PASS**, **137.6 ms** warm TTFT), **3.26 s** cold start (**5.4x** faster than TensorFold baseline), **19.09 GiB** peak RSS (**-2.56 GiB** wired arena savings).

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)**
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — runs comfortably inside **~19.1 GiB** peak RSS with 0.0 MB swap.
- **OS & Toolchain:** macOS 26.2+ / 27+, Xcode Command Line Tools (`clang++` with C++20, Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ `.venv`.

---

## 2. Intended Model Weights

This repository contains **engine code only** (no model weights). Download the official weights (which include the built-in Block-8 DSpark drafter weights in the same checkpoint) from Hugging Face using the `hf` CLI:

| Role | Hugging Face Repository | Footprint |
| --- | --- | --- |
| **Target + Built-in DSpark Drafter** | [`thinking-machines/Inkling-2-Mini`](https://huggingface.co/thinking-machines/Inkling-2-Mini) | ~19 GiB runtime RSS (hybrid NVFP4 + MXFP8 MoE + Looped Transformer + embedded DSpark Block-8) |

```bash
# Install Hugging Face CLI if needed: brew install huggingface-cli (or uv tool install huggingface_hub)
hf download thinking-machines/Inkling-2-Mini \
  --local-dir "$HOME/models/thinking-machines/Inkling-2-Mini"
```

---

## 3. What Changes Were Made & Metrics Optimized

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_inkling2.metal`, `src/engine.hpp`) to replace heavy Python/TensorFold stacks and hill-climbed across **Move 37 Rounds 1, 2, and 3**:

### Key Engineering Breakthroughs
- **Move 37 Round 1 (Bare-Metal Looped Transformer + Native NVFP4/MXFP8 MoE & DSpark):**
  - Implemented Inkling-2-Mini's 48-visit looped transformer, banded-sink Flash Attention + short causal convolutions, hybrid NVFP4/MXFP8 MoE routing, and embedded Block-8 DSpark drafter (Q8/Q4 Markov head + 5-layer transformer) directly in Metal 4.1 with **5/5 exact top-5 parity** and **128/128 exact AR vs DSpark match**.
  - Parallelized controller mixing (`64-TG ctrl_down_b16` + `36*M-TG ctrl_mix_h`), fused loop preparation, and introduced the **Martingale / Wald's-identity Bayes-Optimal Verify Depth Pruner**.
- **Move 37 Round 2 (Zero-Spill BF16 GEMV, Unpack-Once Grouped MoE & Deferred Prefill Observe):**
  - Zero-spill `TG=128` templated `BF16 GEMV` (`M=1..4` 2-row/SG, `M=5..8` 1-row/SG, Split-K `o_proj` for `M≥9`) and **Unpack-Once Zero-Spill NVFP4 & MXFP8 Grouped MoE** (`CNT=1..8`, 1-pair/SG GU, 2-row/SG Down).
  - Extended `encode_bf16_linear` `p_gemm_bf16_nax_m16` up to `M≤64` (eliminating starved M=128 tiles at `M=33..64`), balanced multi-chunk prefill, and **deferred last-chunk `dspark_observe`** fused into the first propose command buffer (`0.00 ms` standalone observe overhead).
  - Native BF16 Metal 4.1 NAX Flash Banded-Sink Attention (`BQ=32, BK=64, D=128`, head-major Q/R with `<16 KB` zero-`smQ` footprint for 2x occupancy) and batched multi-stream `c4` DSpark (`VarSlotLayout` + batched Markov head).
- **Move 37 Round 3 (Exact Arena Sizing, Magic-FP16 Q4 Half-NAX, Block-Shared DSpark Attn, Tree Verify & `c4_max_m=32`):**
  - **Exact `MetalArena` sizing hints** cut **2.56 GiB** of wired GPU slab waste (peak RSS held at **18.86–19.09 GiB** with 0.0 MB swap).
  - **Double-Buffered Magic-FP16 Q4 Half-NAX** for DSpark layers + **8x-less-KV Block-Shared `ink_dspark_attn`** (`Grid=n_active*24, TG=256`) + **Coalesced Multi-TG 512B-burst `ink_dspark_rnn_fast/batch`** (`Grid=64*ns, TG=128`) + fused `p_dsp_qkv_rope` (deletes 5 dispatches + 5 barriers per propose).
  - **Zero-TG-Mem Direct-Device NAX** (`p_gemm_bf16_nax_m64`) for `M≥33`, linear `tgid.x` unembed addressing (eliminating TLB thrash on the 922 MB unembed matrix), and single-pass 4-wide fused CPU Leviathan-Chen `T>0` verifier.
  - **Zero-Extra-Pass Adaptive Multi-Branch DSpark Speculative Tree** (`BR=2` default via `INK_MAX_TREE_BR`) and unlocked **`INK_C4_MAX_M=32`** with `p_unembed_nax_m32` reading the unembed table once across all 4 concurrent streams (+8.6% `c4` throughput).

### Before / After Verified Benchmark Table

| Metric | Control 0 / Baseline | M5 Max Move 37 R3 (`inkling-2-mini-metal`) | M5 Ultra Verified (`inkling-2-mini-metal`) |
| --- | ---: | ---: | ---: |
| **Cold Start** | 17.50 s (TensorFold) | **3.26 s (5.37x faster)** | **4.91 s** (1.87 s weights) |
| **Peak RSS / Swap Delta** | 20.12 GiB | **19.09 GiB (-2.56 GiB wired) / 0.0 MB** | **18.96 GiB / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 78.2 tok/s | **122.9 tok/s (+57.1%)** | **146.8 tok/s** |
| **`c1` `T=0.0` Peak Decode** | — | **150.6 tok/s** | **188.7 tok/s** |
| **`c1` `T=0.6` Median Decode** | 80.1 tok/s | **115.3 tok/s (+43.9%)** | **130.5 tok/s** |
| **Thinking Mode Decode** | — | **135.9 tok/s (PASS)** | **170.9 tok/s (PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | 126.8 tok/s | **191.6 / 269.6 tok/s** | **244.6 / 346.4 tok/s** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | **162.9 / 243.3 tok/s** | **225.2 / 327.4 tok/s** |
| **4K Cold Prefill (Needle)** | — | **2,506.8 tok/s (PASS)** | **5,818.8 tok/s (PASS)** |
| **4K Warm TTFT** | 921.6 ms (8K warm) | **117.0 ms** | **89.7 ms** |
| **16K Cold Prefill (3/3 Needle)** | — | **2,455.1 tok/s (3/3)** | **6,074.6 tok/s (3/3)** |
| **16K Warm TTFT** | — | **137.6 ms** | **113.3 ms** |
| **AR vs DSpark Exact Parity** | — | **128/128** | **128/128 (5/5 Top-5)** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | **PASS** | **PASS** |

---

## 4. How We Did It & Skills Used

Every optimization round was guided by hardware roofline modeling, kernel-level microprofiling, noise-controlled A/B gating, and live 8-stage HTTP qualification using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Roofline ceiling calculation, Control 0 reference capture, disciplined A/B experiment ledger, and full-context stability verification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Step-back architectural reframing that yielded zero-extra-pass multi-branch DSpark trees, double-buffered Magic-FP16 Q4 Half-NAX, block-shared DSpark attention, and single-read `M≤32` unembed verification.

---

## 5. Self-Contained Recreation Prompt

If you prefer to build this engine from scratch on your own Apple Silicon Mac without trusting prewritten source code, paste the prompt below into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MPP NAX) single-Mac inference engine and OpenAI/Anthropic HTTP server from scratch for official `thinking-machines/Inkling-2-Mini` on macOS (Apple M5 Max / M5 Ultra).

Follow the `inference-optimisation-skill` (https://github.com/sybil-solutions/inference-optimisation-skill) and `move-37` (https://github.com/DannyMac180/skills/tree/main/move-37) methodology strictly:
1. Measure DRAM bandwidth and FP16/BF16 GEMM TFLOPS first, and capture a Control 0 baseline (6 prompts at T=0.0 & T=0.6, c4 concurrency, 4K/16K Needle prefill, and exact top-5 logit parity).
2. Implement a direct safetensors loader and exact-sized wired `MetalArena` (~19 GiB total RSS, 0 MB swap) for Inkling-2-Mini's 48-visit looped transformer, short causal convolutions, banded-sink attention, hybrid NVFP4 + MXFP8 MoE, and embedded Block-8 DSpark drafter.
3. Implement Metal 4.1 kernels (`kernels_inkling2.metal`):
   - Zero-spill `TG=128` templated BF16 GEMV (`M=1..8`), Direct-Device NAX (`M>=33`), and Unpack-Once zero-spill NVFP4 & MXFP8 Grouped MoE (`CNT=1..8`).
   - Head-major zero-`smQ` (<16 KB) Metal 4.1 NAX Flash Banded-Sink Attention (`BQ=32, BK=64, D=128`) and parallel-L FIR short-conv prefill.
   - Double-buffered Magic-FP16 Q4 Half-NAX for DSpark layers, fused Split-QKV+RoPE, block-shared DSpark attention, coalesced multi-TG Markov RNN, and deferred last-chunk `dspark_observe` fused into the first propose command buffer.
   - Zero-extra-pass adaptive multi-branch DSpark speculative tree (`BR=2`) with Martingale Bayes-optimal verify-depth pruning, single-pass 4-wide fused CPU Leviathan-Chen `T>0` verifier, and batched `c4` DSpark (`c4_max_m=32`) with linear `tgid.x` unembed addressing.
4. Wrap the C API in a FastAPI/Uvicorn HTTP server (`server.py`) supporting OpenAI `/v1/chat/completions`, `/v1/completions`, Anthropic `/v1/messages` (streaming & non-streaming, thinking blocks), `/health`, and `/stats`.
5. Run noise-controlled A/B experiments logged to a JSONL ledger and verify the winner with a full 8-stage live HTTP qualification gate (128/128 AR vs DSpark parity, 3/3 16K Needle, warm prefix caching, thinking mode, Anthropic parity, 0 MB swap).
```

---

## 6. Build, CLI Flags, Environment Variables & Usage

### Build & Isolated Python Setup (`uv`)

```bash
# 1. Build libinkling2_mini_metal.dylib and inkling2-mini-test
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .
```

### Start, Stop & Check Status

```bash
# Start local background server (default port 8001)
./start.sh start \
  --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini" \
  --port 8001

# Foreground run
./start.sh run --port 8001

# Status / Stop / Restart
./start.sh status
./start.sh stop
./start.sh restart

# Optional: control a remote peer Mac over SSH
./start.sh start --peer-host my-mac-studio --peer-dir "~/inkling-2-mini-metal" --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini"
```

### CLI Flags (`start.sh` & `server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host |
| `--port` | `8001` | HTTP bind port |
| `--model-dir` | `$HOME/models/thinking-machines/Inkling-2-Mini` | Path to model weights |
| `--model-id` | `Inkling-2-Mini` | Served OpenAI/Anthropic model ID |
| `--draft-k` | `7` | DSpark draft horizon `K` (`1..7`) |
| `--no-dspark` | off | Disable DSpark speculative decoding (pure AR) |
| `--bf16-head` | off | Keep DSpark draft head in BF16 instead of Q4 |
| `--no-bayes-pruner` | off | Disable Bayes-optimal verify-depth pruning |
| `--q4-markov` | off | Use Q4 Markov head instead of exact Q8 Markov head |
| `--max-tree-br` (`server.py`) | engine default | Override `INK_MAX_TREE_BR` tree branching factor (`0..4`) |
| `--max-tree-b` (`server.py`) | engine default | Override `INK_MAX_TREE_B` max tree verify nodes (`8..16`) |
| `--c4-max-m` (`server.py`) | `32` | Override `INK_C4_MAX_M` concurrent verify batch cap (`8..32`) |
| `--tree-penalty-ms` (`server.py`) | engine default | Override `INK_TREE_PENALTY_MS` MoE extra-expert penalty (ms) |
| `--peer-host` (`start.sh`) | unset | Optional SSH host to forward `start/stop/restart/status` |
| `--peer-dir` (`start.sh`) | same dir | Remote repository directory when `--peer-host` is set |
| `--peer-url` (`start.sh`) | unset | Optional remote HTTP health URL for `status` |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `INKLING_MINI_MODEL_DIR` | `$HOME/models/thinking-machines/Inkling-2-Mini` | Target weights path |
| `HOST` / `INKLING_MINI_HOST` | `0.0.0.0` | Bind host |
| `PORT` / `INKLING_MINI_PORT` | `8001` | Bind port |
| `MODEL_ID` / `INKLING_MINI_MODEL_ID` | `Inkling-2-Mini` | Served model ID |
| `DRAFT_K` / `INKLING_MINI_DRAFT_K` | `7` | DSpark speculative horizon |
| `PYTHON_BIN` / `INKLING_MINI_PYTHON` | `.venv/bin/python` | Python interpreter path |
| `PEER_HOST` / `PEER_DIR` / `PEER_URL` | unset | Optional SSH remote peer management |
| `INK_MAX_TREE_BR` | engine default (`2`) | Adaptive DSpark speculative tree branching factor (`0..4`) |
| `INK_MAX_TREE_B` | `10` | Max speculative tree verify nodes (`8..16`) |
| `INK_C4_MAX_M` | `32` | Max batched verify tokens across concurrent streams (`8..32`) |
| `INK_TREE_PENALTY_MS` | engine default | MoE extra-expert cost penalty (ms) in Bayes tree DP |

### API Examples

**OpenAI Chat Completions (Streaming):**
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

**Anthropic Messages API:**
```bash
curl -s http://127.0.0.1:8001/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "Explain virtual memory and TLBs briefly."}]
  }'
```

---

## License

MIT License — see [LICENSE](LICENSE).
