# inkling-2-mini-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for official **`thinking-machines/Inkling-2-Mini`** (hybrid NVFP4 + MXFP8 MoE + 48-visit Looped Transformer + BF16 KV cache) with lossless **Block-8 DFlash2** (auto-detected) and **embedded DSpark** speculative decoding, **Adaptive Multi-Branch Speculative Trees (`BR=2`)**, **Bayes-Optimal Verify Depth Pruning**, and **Zero-Copy Prefix Caching**.

> **Headline Verified Results (Move 37 Round 4 — Official NVFP4+MXFP8 + Lossless DFlash2 `32K` + `BR=2` Tree, `256/256` Exact AR Parity, `0.0 MB` Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU, live HTTP port `8001` — Move 37 R4 Winner):** **170.7–171.6 tok/s** median `c1` (`T=0.0`, **`217–221 tok/s`** code, **`235.6–240.4 tok/s`** peak math), **153.6 tok/s** median `c1` (`T=0.6`, peak **`242.1 tok/s`**), **211.0 tok/s** thinking mode, **264.9 tok/s** `c4` agg E2E (**433.0 tok/s** sum decode, `T=0.0`) & **258.5 / 385.1 tok/s** (`T=0.6`), **7,194 tok/s** raw `8K` / **6,818 tok/s** raw `16K` cold prefill (**6,524 tok/s** HTTP E2E `8K` / **6,427 tok/s** HTTP E2E `16K`, **3/3 16K Needle PASS**, **90.7 ms** 4K / **115.7 ms** 16K warm TTFT), **4.11 s** cold start, **19.77 GiB** peak RSS (**0.0 MB** swap).
> - **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R3 Embedded DSpark):** **122.9 tok/s** median `c1` (`T=0.0`, peak **150.6 tok/s** — **+57.1%** over Control 0), **115.3 tok/s** `c1` (`T=0.6`), **135.9 tok/s** thinking mode, **191.6 tok/s** `c4` agg E2E (**269.6 tok/s** sum decode), **2,507 tok/s** 4K / **2,455 tok/s** 16K cold prefill (**3/3 Needle PASS**), **3.26 s** cold start, **19.09 GiB** peak RSS.

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)**
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — runs comfortably inside **~19–20 GiB** peak RSS with 0.0 MB swap.
- **OS & Toolchain:** macOS 26.2+ / 27+, Xcode Command Line Tools (`clang++` with C++20, runtime Metal 4.1 `.metal` compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ `.venv`.

---

## 2. Intended Model Weights

This repository contains **engine code only** (no model weights). Download the official weights (which include the built-in Block-8 DSpark drafter) and optionally the external NVFP4 Block-8 DFlash2 drafter (auto-detected if placed in `<model_dir>/dflash2` or passed via `--dflash2-dir`; falls back seamlessly to embedded DSpark if omitted):

| Role | Hugging Face Repository | Footprint |
| --- | --- | --- |
| **Target + Built-in DSpark Drafter** | [`thinking-machines/Inkling-2-Mini`](https://huggingface.co/thinking-machines/Inkling-2-Mini) | ~19.1 GiB runtime RSS (official hybrid NVFP4 + MXFP8 MoE + Looped Transformer + embedded DSpark) |
| **Optional NVFP4 DFlash2 Drafter** | [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated) (`dflash2/` subdir) / [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | +325 MiB pinned GPU memory (`model.safetensors` + `df2-vocab-32k.u32`) |

```bash
# 1. Official target model + embedded DSpark drafter
hf download thinking-machines/Inkling-2-Mini   --local-dir "$HOME/models/thinking-machines/Inkling-2-Mini"

# 2. Optional: NVFP4 DFlash2 drafter + 32K vocab shortlist (auto-detected in <model_dir>/dflash2)
hf download grant-ai/Inkling-2-Mini-EXL3-Liberated   --include "dflash2/*"   --local-dir "$HOME/models/thinking-machines/Inkling-2-Mini"
```

---

## 3. What Changes Were Made & Metrics Optimized

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_inkling2.metal`, `metal/dflash2_kernels.metal`, `src/engine.hpp`) and hill-climbed across **Move 37 Rounds 1–4**:

### Key Engineering Breakthroughs
- **Move 37 Round 4 (Lossless NVFP4 DFlash2 + Barrier-Wave Elimination + Single-Chunk 8K Prefill):**
  - **Lossless 5-Layer Block-8 DFlash2 Drafter (`metal/dflash2_kernels.metal`, `src/weights.hpp`, `src/engine.hpp`):** Auto-detects NVFP4 DFlash2 checkpoints (`--dflash2-dir` / `<model_dir>/dflash2` / sibling fallback, with zero-config fallback to embedded DSpark). Decodes & packs all 37 NVFP4 linear matrices directly to `Q4_G64` on 16 CPU threads (`< 0.1s`, zero BF16 temporary buffer), keeps `predecessor_codebook`/`successor_codebook` in native NVFP4, gathers the `42.5 MB` SLC-resident `32K` shortlist `q4_unembed_32k`, runs triple-fused `df2_conv_res_norm_sk` (SK reduce + grouped 2-tap conv + residual + RMSNorm), block-shared SWA-2048 `df2_attn`, deferred zero-overhead `encode_dflash2_observe`, and extracts zero-extra-cost multi-branch trees (`BR=2`) from the full `16×16` bilinear selector transition matrix (`df2_edges_nvfp4`).
  - **Metal Barrier-Wave Elimination (`786 -> 629` waves at `B=8` (`-157` waves), `1,738 -> 869` waves at 8K prefill (`-869` waves)):** Fused `ink_conv_qkv_prep` (`-48` barriers), threadgroup-staged `ink_gemv_bf16_o_sconv_b1/mb` (`-48` barriers, `256/256` bit-exact), `ink_ctrl_apply_norm_qkv` (`-24`), `ink_ctrl_apply_norm` at `M≥6` (`-24`), `ink_loop_messages_norm` (`-2`), and `ink_moe_combine_mlp_sconv_prefill` (`-48` barriers & `-1.82 GB`/4K DRAM). Confirmed via ablation (`485` waves `-301` cut) that preserving high TG occupancy across all 80 M5 Ultra cores beats low-occupancy single-TG fusions.
  - **Prefill Breakthrough (`7,194 tok/s` raw 8K / `6,818 tok/s` raw 16K):** Single-buffered `8 KB` `BM=64` NAX MoE (`nax64_sb`, 4 TGs/core), far-past zero-`rel_proj` loop + `fast::exp2` in `ink_attn_prefill_flash_nax`, chunk-4 zero-spill grouped MoE (`grp4`), and single-chunk `MAX_M=8192` (`SWA_RING=9216`) halving 8K weight DRAM reads (`36.4 -> 18.2 GiB`) and barrier waves.
- **Move 37 Rounds 1–3 (Bare-Metal Looped Transformer, Exact Arena Sizing, Magic-FP16 Q4 Half-NAX & Adaptive Tree Verify):**
  - Bare-metal 48-visit looped transformer with banded-sink NAX Flash Attention (`BQ=32, BK=64, D=128`, `<16 KB` zero-`smQ` 2x occupancy), hybrid NVFP4 + MXFP8 MoE, embedded Block-8 DSpark drafter, exact `MetalArena` sizing hints, zero-extra-pass `BR=2` Bayes-optimal speculative tree pruner, exact Leviathan-Chen `T>0` verifier, and `c4` concurrent batching (`c4_max_m=32`).

### Before / After Verified Benchmark Table

| Metric | Control 0 / Baseline | M5 Max Move 37 R3 (DSpark) | M5 Ultra Move 37 R3 (DSpark) | M5 Ultra Move 37 R4 (**DFlash2 + Barriers + 8K**) |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start** | 17.50 s | 3.26 s | 4.91 s | **4.11 s** (1.89 s weights) |
| **Peak RSS / Swap Delta** | 20.12 GiB | 19.09 GiB / 0.0 MB | 19.11 GiB / 0.0 MB | **19.77 GiB / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 78.2 tok/s | 122.9 tok/s | 153.85 tok/s | **170.69–171.60 tok/s (+11.5%)** |
| **`c1` `T=0.0` Code (`code_fib`)** | — | — | — | **217.4–221.2 tok/s** |
| **`c1` `T=0.0` Peak (`math_dp`)** | — | 150.6 tok/s | 200.93 tok/s | **235.55–240.39 tok/s (+19.6%)** |
| **`c1` `T=0.6` Median / Peak** | 80.1 tok/s | 115.3 tok/s | 136.72 tok/s | **153.61 / 242.05 tok/s (+12.4%)** |
| **Thinking Mode Decode** | — | 135.9 tok/s (PASS) | 175.96 tok/s (PASS) | **211.03 tok/s (+19.9%, PASS)** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | 126.8 tok/s | 191.6 / 269.6 tok/s | 241.1 / 353.6 tok/s | **264.89 / 432.96 tok/s (+22.4% sum)** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | 162.9 / 243.3 tok/s | 242.0 / 331.5 tok/s | **258.49 / 385.11 tok/s (+16.2% sum)** |
| **4K Cold Prefill (CLI Raw / HTTP)** | — | 2,506.8 tok/s | 5,863 tok/s (HTTP) | **7,062.5** (CLI) / **5,826.0** (HTTP, PASS) |
| **8K Cold Prefill (CLI Raw / HTTP)** | — | — | — | **7,193.6** (CLI) / **6,523.8** (HTTP, PASS) |
| **16K Cold Prefill (CLI Raw / HTTP)** | — | 2,455.1 tok/s (3/3) | 6,048 tok/s (HTTP, 3/3) | **6,817.8** (CLI) / **6,427.0** (HTTP, **3/3 PASS**) |
| **4K / 16K Warm Prefix TTFT** | 921.6 ms | 117.0 / 137.6 ms | 89.9 / 112.6 ms | **90.7 ms / 115.7 ms (PASS)** |
| **AR Exact Parity / Anthropic API** | — | 128/128 / PASS | 256/256 / PASS | **256/256 (DFlash2 & DSpark) / PASS (NS+SSE)** |

---

## 4. Acknowledgements & Credits

The Move 37 Round 4 breakthroughs in this engine build directly on open research, benchmarks, and architectural insights shared by the Apple Silicon & speculative decoding community:

- **`incoai` / `z-lab`** — Original Block-8 **DFlash2** drafter architecture and weights ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)).
- **`@grantoverton`** — NVFP4-4/6 DFlash2 drafter checkpoint, `32K` vocabulary shortlist, and TensorFold Metal DFlash2 reference architecture ([X post](https://x.com/grantoverton/status/2127855259871740181) · [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated) · [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr)).
- **`@CerebralCoding_`**, **`@ddalcu`**, and **`@ivanfioravanti`** — `mlx-serve` `v26.11.4` M5 Ultra DFlash2 benchmarks, grouped MoE tuning, and far-past zero-`rel_proj` attention loop past `R=1024` ([`@CerebralCoding_` X post](https://x.com/CerebralCoding_/status/2126230441187213370) · [`@ddalcu` X post](https://x.com/ddalcu/status/2126119551980949820) · [`ddalcu/mlx-serve v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4) PRs `#1331`, `#1337`, `#1338` · [`github.com/CerebralCoding`](https://github.com/CerebralCoding)).
- **`@VTX_727`** — Metal barrier-wave elimination insights on Inkling-2-Mini's 48-visit looped transformer ([X post](https://x.com/VTX_727/status/2129959061118468563)).
- **`@haxlys_JH`** — Splash 1.8.0 → 1.8.1 counterbalanced ABBA benchmark methodology and M5 Ultra F16 + DFlash2 reference ([X post](https://x.com/haxlys_JH/status/2132417155832611180) · [`incoai/splash`](https://github.com/incoai/splash)).
- **Optimization Methodology Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## 5. Build, CLI Flags, Environment Variables & Usage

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
# Start local background server (default port 8001; auto-detects DFlash2 if present, else DSpark)
./start.sh start   --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini"   --port 8001

# Explicit DFlash2 directory or force embedded DSpark fallback
./start.sh start --dflash2-dir "$HOME/models/Inkling-2-Mini-DFlash2" --port 8001
./start.sh start --no-dflash2 --port 8001

# Foreground run / Status / Stop / Restart
./start.sh run --port 8001
./start.sh status
./start.sh stop
./start.sh restart
```

### CLI Flags (`start.sh` & `server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host |
| `--port` | `8001` | HTTP bind port |
| `--model-dir` | `$HOME/models/thinking-machines/Inkling-2-Mini` | Path to target model weights |
| `--model-id` | `Inkling-2-Mini` | Served OpenAI/Anthropic model ID |
| `--dflash2-dir` | auto-detect | Explicit path to optional DFlash2 drafter directory |
| `--no-dflash2` | off | Force embedded DSpark drafter instead of external DFlash2 |
| `--draft-k` | `7` | Speculative draft horizon `K` (`1..7`) |
| `--no-dspark` | off | Disable speculative decoding completely (pure AR) |
| `--bf16-head` | off | Keep DSpark draft head in BF16 instead of Q4 |
| `--no-bayes-pruner` | off | Disable Bayes-optimal verify-depth pruning |
| `--q4-markov` | off | Use Q4 Markov head instead of exact Q8 Markov head (DSpark) |
| `--max-tree-br` (`server.py`) | `2` | Override `INK_MAX_TREE_BR` tree branching factor (`0..4`) |
| `--max-tree-b` (`server.py`) | `8` | Override `INK_MAX_TREE_B` max tree verify nodes (`8..16`) |
| `--c4-max-m` (`server.py`) | `32` | Override `INK_C4_MAX_M` concurrent verify batch cap (`8..32`) |
| `--peer-host` / `--peer-dir` / `--peer-url` (`start.sh`) | unset | Optional SSH remote peer management |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `INKLING_MINI_MODEL_DIR` | auto-detect | Target weights path |
| `INK_DFLASH2_DIR` | auto-detect | Optional external DFlash2 drafter directory |
| `INK_NO_DFLASH2` | `0` | Set `1` to disable external DFlash2 and fall back to embedded DSpark |
| `INK_DF2_FULL_VOCAB` | `0` | Set `1` to score full 200K vocab in DFlash2 instead of 32K SLC shortlist |
| `INK_MAX_TREE_BR` / `INK_MAX_TREE_B` | `2` / `8` | Adaptive multi-branch speculative tree controls |
| `INK_C4_MAX_M` | `32` | Max batched verify tokens across concurrent streams (`8..32`) |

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
