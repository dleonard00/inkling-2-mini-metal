# inkling-2-mini-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and **zero-Python-hot-loop native C++20** OpenAI/Anthropic-compatible HTTP server (`build/inkling2-mini-http`, with `server.py` fallback) for official **`thinking-machines/Inkling-2-Mini`** (hybrid NVFP4 + MXFP8 MoE + 48-visit Looped Transformer + BF16 KV cache) with lossless **Block-8 DFlash2** (auto-detected) and **embedded DSpark** speculative decoding, **3-Bucket Concurrent Wave MoE Dispatch (`grp4 + nax16_db + nax64_sb`)**, **Padded `BM=128 BK=128` 8-SG Software-Pipelined Prefill MoE**, **32-Slot Continuous Batching (`c32` >1,400 sum tok/s)**, **Adaptive Multi-Branch Speculative Trees (`BR=3` on M5 Ultra)**, **Zero-RSS Hybrid GPU Batched Top-K `T>0`**, **8-Gram Prompt-Lookup Hybrid**, and **Single-Pass Split-KV Prefix Caching**.

> **Headline Verified Results (Move 37 Round 8 — 3-Bucket Concurrent Wave MoE, `BM=128 BK=128` Padded `LDS=136` 8-SG Prefill MoE, Split-K NAX Router/Ctrl/`o_proj`, Single-Instruction NAX Controller Mix `M=6..16`, UltraFusion Dual-Die Eager Conv States, `NSActivityLatencyCritical`, `MAX_SLOTS=32` (`c32`), Zero-Xcode Runtime Metal 4.1, `128/128` Exact AR Parity, `0.00 MB` Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU, live HTTP port `8001` — Move 37 R8 Winner, `32` slots):** **3.78 s** cold start (`1.89 s` weight load), **19.31 GiB** cold / **19.97 GiB** peak RSS (**`-0.47 GiB` cold RSS vs R7 even with `2×` slots!**, **0.00 MB** swap, **0** IOGPU errors), **`1,022.21 agg / 1,409.28 sum_dec`** **`c32` `T=0.0`** (NEW! `426.1 ms` TTFT) & **`878.47 agg / 1,276.58 sum_dec`** **`c32` `T=0.6`** (`324.4 ms` TTFT!), **`682.21 agg / 977.66 sum_dec`** **`c16` `T=0.0`** (**`+19.6%` agg / `+22.5%` sum vs R7**, TTFT **`-16.4%`** to `236.6 ms`!), **`590.78 agg / 866.70 sum_dec`** **`c16` `T=0.6`** (**`+8.4%–10.4%` agg / `+16.6%–24.7%` sum vs R7**, `239.2 ms` TTFT), **`424.57 agg / 578.36 sum_dec`** **`c8` `T=0.0`** (`+3.3% / +4.2%`, `196.8 ms` TTFT) & **`398.87 agg / 576.53 sum_dec`** **`c8` `T=0.6`** (**`+5.3%` agg / `+8.3%` sum vs R7**!), **`156.96 med / 226.57 peak`** `c1` `T=0.6` (**`+6.0%` med**), **`204.95 tok/s`** Thinking `T=0.6` (`196.60` `T=0.0`), **`158.45 med / 213.10 peak`** `c1` `T=0.0` (`M=8` raw verify **`21.36 → 20.09 ms`** **`+6.3%`**, `M=32` **`45.03 → 40.17 ms`** **`+12.1%`**, `M=128` **`78.40 → 65.92 ms`** **`+18.9%`**!), **`228.77 tok/s`** `file_edit` 8-gram PASS, **`6,530.3 tok/s`** HTTP `4K` (`+2.1%`, **`7,182.8` raw**, **`63.5 ms` warm = `-7.2%`**), **`7,009.0 tok/s`** HTTP `8K` (**`+3.6%`**, **`7,339.4` raw**!), **`6,765.5–6,776.7 tok/s`** HTTP `16K` (**`+3.7%`**, `73.2 ms` warm, **`3/3` 16K Needle PASS**), **`128/128`** exact `AR==DFlash2`, **`0.000000`** bit-exact `nax128_bk128 == nax64_sb`, **`EXACT`** `c1 == c4`, Zero-Xcode runtime `.metal` PASS, OpenAI `/v1/completions` NS+SSE & Anthropic `/v1/messages` NS+SSE PASS (`ALL_PASS=True`).
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R7 Baseline, `16` slots):** **3.11 s** wall, **19.26–19.78 GiB** RSS, **164.24 / 220.74** `c1 T=0`, **306.24** `file_edit`, **148.12 / 222.86** `c1 T=0.6`, **281.14 / 408.68** `c4 T=0`, **402.44–410.90 / 543.33–554.80** `c8 T=0`, **378.75 / 532.49** `c8 T=0.6`, **570.27 / 781.37–798.00** `c16 T=0` (`283.1 ms` TTFT), **535.30–545.10 / 695.16–743.60** `c16 T=0.6`, **6,396.9 / 6,767.9 / 6,527.7** HTTP 4K/8K/16K (`68.4 / 75.2 ms` warm).
> - **Apple M5 Max (128 GiB, 40-core GPU, live HTTP port `8001` — Move 37 R7: `BM=16` DB NAX MoE + Two-Regime `HETERO_BATCH` + `MAX_SLOTS=16` + Batched DF2 Observe + 2-Barrier FA + Escalating 8-Gram):** **2.90–2.93 s** cold start, **19.24–19.71 GiB** peak RSS (**0.0 MB** swap, **0** IOGPU errors, `+0.19 GiB` only for `2×` slots!), **135.91 tok/s** median `c1` (`T=0.0`, **`197.87 tok/s`** peak, **`233.04 tok/s`** `file_edit` escalating 8-gram **`+23.4%`** exact `753` tok), **234.55 agg / 351.50 sum_dec** `c4` (`T=0.0`, **`+7.5% / +11.6%`**, `299.42 tok/s` native C++), **222.07 agg / 333.15 sum_dec** `c4` (`T=0.6`, **`+10.4% / +17.1%`**), **325.61 agg / 432.99 sum_dec** `c8` (`T=0.0`, **`+34.1% / +32.5%`**, `307 ms` TTFT), **287.33 agg / 412.37 sum_dec** `c8` (`T=0.6`, **`+25.1% / +37.9%`**), **472.24 agg / 648.79 sum_dec** `c16` (`T=0.0`, **`+95.5% / 1.96×`**, `451–532 ms` TTFT = **`16.8×–19.8×` faster**!), **387.40 agg / 536.11 sum_dec** `c16` (`T=0.6`, **`+75.7% / 1.76×`**, `514–537 ms` TTFT = **`19.6×–20.4×` faster**!), **2,867.3 tok/s** HTTP `4K` (`+16.2%`) & **2,713.8 tok/s** HTTP `16K` (`+9.8%`, **`3/3` 16K Needle PASS**), **`128/128`** exact `AR==DFlash2`, **`0.000000`** max logit diff `nax16_db == nax64_sb`, Anthropic NS+SSE & `/v1/completions` PASS (`ALL_PASS=True`).
> - **Apple M5 Ultra (512 GiB, 80-core GPU — Move 37 R6 Baseline):** **2.78 s** cold start (runtime `.metal`), **19.22–19.57 GiB** RSS (**0.0 MB** swap), **164.52–165.82** `c1 T=0`, **179.36** `file_edit`, **281.27–283.22 / 394.64–396.06** `c4 T=0`, **395.88 / 508.20** `c8 T=0`, **351.98–358.62 / 495.94** `c8 T=0.6`, **6,378 / 6,724 / 6,492** HTTP 4K/8K/16K.
- **Apple M5 Max (128 GiB, 40-core GPU — Move 37 R3 Embedded DSpark):** **122.9 tok/s** median `c1` (`T=0.0`, peak **150.6 tok/s** — **+57.1%** over Control 0), **115.3 tok/s** `c1` (`T=0.6`), **135.9 tok/s** thinking mode, **191.6 tok/s** `c4` agg E2E (**269.6 tok/s** sum decode), **2,507 tok/s** 4K / **2,455 tok/s** 16K cold prefill (**3/3 Needle PASS**), **3.26 s** cold start, **19.09 GiB** peak RSS.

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

Built from scratch in bare-metal Metal 4.1 (`metal/kernels_inkling2.metal`, `metal/dflash2_kernels.metal`, `src/engine.hpp`, `src/http_server.cpp`) and hill-climbed across **Move 37 Rounds 1–8**:

### Key Engineering Breakthroughs
- **Move 37 Round 8 (3-Bucket Concurrent Wave MoE, `BM=128 BK=128` Padded `LDS=136` 8-SG Prefill MoE, Split-K NAX Router/Ctrl/`o_proj`, Single-Instruction NAX Controller Mix, UltraFusion Dual-Die Eager Conv States & `MAX_SLOTS=32` `c32`):**
  - **Move 37 3-Bucket Concurrent Wave MoE (`ink_router_select_sk_and_split_tiles`, `M = 24..256`):** Eliminates both small-count NAX row waste (`c <= 4`, ~50% of active experts) AND heavy-expert multi-tile weight re-reads (`c > 16`, 2×–4× DRAM re-reads in fixed `BM=16`) by partitioning active experts into three 100%-disjoint buckets dispatched concurrently in ONE wave before ONE barrier: `c <= 4` → zero-barrier FP32 `grp4` (reading `norm_q` directly with zero `moe_gather` and aliasing upper idle `moe_mid + 8 MiB` for 0 extra RSS), `5 <= c <= 16` → `nax16_db`, and `c > 16` → `nax64_sb` (1× DRAM weight read). Cuts raw `M=48` **`-14.9%`**, `M=96` **`-17.2%`**, `M=128` **`-15.9%`** (`78.40 → 65.92 ms`), and `M=256` (`99.22 → 92.03 ms` even with full 256-row logits!).
  - **Prefill MoE Rocket (`ink_moe_{gu,down}_{nvfp4,mxfp8}_nax128_bk128` — `0.000000` Bit-Identical to `nax64_sb`!):** 8-simdgroup `BM=128 BN=64 BK=128` with bank-conflict-free padded `smW[64 * 136]` (`17.4 KiB` → 2 TGs/core) and software-pipelined DRAM weight prefetch overlapped across `op.run`, halving both tile count and K-loop barriers (`36 → 18` GU, `18 → 9` Down) across all 48 visits. Pushes live HTTP cold prefill to **`6,530.3 tok/s`** 4K (`7,182.8` raw), **`7,009.0 tok/s`** 8K (`7,339.4` raw!), and **`6,765.5–6,776.7 tok/s`** 16K (`3/3` Needle PASS).
  - **Eliminating 80-Core M5 Ultra GPU Starvation (Split-K NAX `ctrl_down`/`router_w`/`o_proj` + Direct-Device `m32_dd` + Single-Instruction `ink_ctrl_apply_nax_m16`):** Replaces 96 single-TG `ctrl_down` (`N=64`) matmuls at `M = 17..256` with parallel Split-K `BM=32` NAX (`48–192` TGs), replaces 4–16-TG `p_unembed_nax` router + 48 `p_router_select` barriers with Split-K `BM=32` NAX + fused tile builder, extends fused Split-K `o_proj + p_sk_attn_sconv` to `M = 9..128` (`-48` barriers), replaces `m16` 2× weight re-read at `M=17..32` with zero-TG-mem `ink_gemm_bf16_nax_m32_dd`, collapses `2*mc` internal TG barriers in `ink_ctrl_down_{qkv_,}b16` to 1 barrier, and adds single-instruction zero-barrier `ink_ctrl_apply_nax_m16` for `M = 6..16` (cutting `M=8` `c1` verify **`21.36 → 20.09 ms`, `+6.3%`**!).
  - **`MAX_SLOTS = 32` (`c32` >1,400 sum tok/s!) + UltraFusion Dual-Die Eager Conv States + Zero-Waste Scratch Aliasing + `NSActivityLatencyCritical`:** Unlocks 32 concurrent continuous-batching slots on `>= 256 GiB` Macs (`16` on `>= 96 GiB`, `8` on `>= 60 GiB`), moves hot conv & rollback states into GPU-first-touched `scratch_arena` on UltraFusion (preventing CPU `memset` Die-0 pinning), aliases `dsp_base_logits = logits_buf` (`-205 MiB`), skips unused legacy DSpark buffers when DFlash2 is active (`scratch=4.05/4.12 GiB`), guards unused DSpark KV blit during prefix copy, and pins macOS QoS with `NSActivityLatencyCritical`. Delivers **`1,022.21 agg / 1,409.28 sum_dec`** at `c32 T=0.0` and **`682.21 agg / 977.66 sum_dec`** at `c16 T=0.0` (**`+19.6%` agg / `+22.5%` sum vs R7**) inside **`19.31 GiB` cold / `19.97 GiB` peak RSS** (`0.00 MB` swap, `0` IOGPU errors).
- **Move 37 Round 5 (Native C++20 `inkling2-mini-http`, `c8` Batching, Zero-RSS Hybrid GPU Top-K, 8-Gram Hybrid & Split-KV Warm Attention):**
  - **Zero-Python-Hot-Loop Native C++20 HTTP/SSE Server (`src/http_server.cpp`, `src/bpe_detok.hpp`, `tokenizer_helper.py`):** Replaces Python `server.py` on the decode/streaming hot path (preserving `INKLING_USE_PYTHON_SERVER=1` fallback). Loads `BpeDetokenizer`, `tokenizer_helper.py` sidecar, and `Inkling2Engine::init()` in parallel with precompiled `build/inkling2_mini.metallib`, cutting cold start **`4.11 s → 2.43 s` (`-40.9%`)**. Includes full Inkling-2 `IDLE/HEADER/THINKING/TEXT/TOOL_JSON` streaming parser, OpenAI `/v1/chat/completions` (NS+SSE+`tool_calls`), `/v1/completions` (NS+SSE), `/v1/models`, `/health`, `/stats`, and Anthropic `/v1/messages` (NS+SSE).
  - **Exact `<|end_message|>` Turn-Boundary LRU Tokenizer Cache + MTPLX `3.1.0` Neutral-Default Fast-Path (`tokenizer_helper.py`):** Exploits verified bit-exact BPE additivity across `<|end_message|>` (`200010`) boundaries to cache tokenized system/conversation prefixes in O(1), and keeps clients sending explicit neutral defaults (`min_p=0.0`, `repetition_penalty=1.0`, `presence_penalty=0.0`, `frequency_penalty=0.0`, `logit_bias={}`) on the batched GPU fast-path (**274.69 agg E2E**, `3/4` exact).
  - **`MAX_SLOTS = 8` (`c8` Continuous Batching) with Lower RSS (`19.77 → 19.56 GiB`):** Expands KV/conv/DSpark/DFlash2 slot descriptors to 8 active slots (`n_slots = 8` auto-detected on `>= 60 GiB` unified memory, `4` on smaller Macs; `INK_MAX_SLOTS` override) with exact `kv_arena` hinting, unlocking **374.05 agg E2E / 570.64 sum_dec** at `c8 T=0.0` and **345.84 agg E2E / 530.34 sum_dec** at `c8 T=0.6` while using `-0.21 GiB` less peak RSS than R4's Python server.
  - **Zero-RSS Hybrid GPU Batched Top-K `T>0` (`ink_topk_f32_stage1/stage2`, `oMLX PR #6203` inspired) + 16-Wide ARM64 NEON:** Aliases idle `moe_mid` scratch (**0.00 MB extra RAM**) to run exact 2-stage Metal Top-K across concurrent batches (`lm_rows >= 9` on `c4`/`c8`, or explicit `1 <= top_k <= 32` on `c1`), while keeping `c1` unconstrained `T>0` on lazy 16-wide ARM64 NEON early-exit sampling (avoiding unnecessary TG barriers across rejected draft slots).
  - **Single-Pass Prefix Checkpoint + Split-KV Warm Attention (`66.8 ms` 4K / `73.8 ms` 16K Warm TTFT):** Captures conv states inline during prefill (`ckpt_local`) right at the `<|end_message|>` boundary (zero duplicate prefill pass, emitted *after* first token) and raises `p_attn_decode_gqa3` Split-KV TG capacity `128 → 512` while routing warm suffixes (`M = 16..63`, `pos >= 1024`) through Split-KV attention — slashing 4K warm TTFT by **`-26.4%`** (`90.7 → 66.8 ms`) and 16K warm TTFT by **`-36.2%`** (`115.7 → 73.8 ms`).
  - **Ultra-Strict 8-Gram Prompt-Lookup Hybrid + M5 Ultra `BR=3` Tree Calibration:** Inline-flushes pending DFlash2 observations inside the verify CB (`0.00 ms` extra CB sync) and engages lossless greedy 8-gram copy proposals (`INK_NGRAM=1`, `avail >= 4`), accelerating `file_edit` to **`256.06 tok/s`** while keeping `256/256` exact AR parity. Auto-detects 80-core M5 Ultra `BR=3, MAX_B=8, PEN=0.3` with flat-curve `t_verify_ema` calibration (`+2.4 tok/s` `T=0`, `+12.8 tok/s` `T=0.6` in controlled A/B).
- **Move 37 Round 7 (`BM=16` Double-Buffered NAX MoE, Two-Regime Global-Max Heterogeneous Bayes Packing, `MAX_SLOTS=16` (`c16`), Batched Multi-Slot DFlash2 Observe, 2-Barrier FlashAttention & Escalating 8-Gram):**
  - **Double-Buffered `BM=16` NAX MoE (`ink_moe_{gu,down}_{nvfp4,mxfp8}_nax16_db`, `0.000000` bit-identical to `nax64_sb` across all 201,088 logits!):** Replaces `64`-row NAX padding waste in the `M = 23..192` multi-stream regime (`1.53×–1.93×` faster cold-DRAM NVFP4 MoE vs `nax64_sb`, and `-6.85 ms` / `1.14×` faster than `grp4` at `M=32`!), eliminating the `M=32 -> M=64` latency cliff (`M=23` M5 Max / **`M=24` M5 Ultra 80C** A/B-verified crossover beating `M=20` across all 5 `c4/c8/c16` aggregate metrics and `M=33` on `c16 T=0.6`, env `INK_MOE_NAX_MIN_M`).
  - **Move 37 Two-Regime Global-Max Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`INK_HETERO_BATCH=1`):** Packs heterogeneous per-stream draft depths across all `2..16` active streams by maximizing global throughput `E_tot / (T_prop + T_ver(M_tot))` over the non-convex two-regime curve (`grp4` for `M < nax_thresh`, `nax16_db` for `M >= nax_thresh`) with cold-spike-proof independent regime EMAs + auto-scaled M5 Ultra 80C priors. Controlled live HTTP A/B proved **`+33.80 pp` speculative acceptance efficiency (`38.27% -> 72.07%`)** and **`+20.3%` `c4` / `+19.8%–22.3%` `c8` / `+17.2%–20.6%` `c16`** on M5 Max — and **`+20.9%` `c4` (`+31.8%` sum), `+22.2%` `c8 T=0`, `+17.4%` `c8 T=0.6`, `+16.1%` `c16 T=0`, `+15.8%` `c16 T=0.6`** over uniform `HETERO=0` on M5 Ultra 80C!
  - **`MAX_SLOTS = 16` (`c16` Continuous Batching) + Batched Multi-Slot DFlash2 Observe (`7.2×` faster) + `BM=64` Q4_G64 Half-NAX (`1.26×–1.45×`):** Expands `kv_arena` lazily to 16 slots (`+0.19 GiB` RSS only, `0.0 MB` swap), packs all pending per-slot DFlash2 observations into ONE shared Q4 weight read (`2.38 ms -> 0.33 ms` at `c8`, `0.66 ms` at `c16`), and batches up to 16 simultaneous cold prompts (`bat_toks <= 4096`), boosting `c16` aggregate **`+95.5%` (`1.96×`)** and slashing `c16` TTFT **`16.8×–20.4×`** (`8.91s -> 0.45–0.53s`).
  - **2-Barrier `BQ=32 BK=64` NAX FlashAttention (`0.00000` bit-exact) + `INK_DF2_PREFILL_WIN=512` (`4×` faster prefill observe) + Deferred Prefix Checkpoint (`gen_tokens >= 3`) + Escalating 8-Gram (`7 -> 7 -> 15 -> 31`, `streak >= 2`) + Turn-Boundary LRU Tokenizer Cache:** Lifts 4K cold prefill **`+16.2%`** (`2,867 tok/s`), 16K cold prefill **`+9.8%`** (`2,714 tok/s`), and `file_edit` **`+23.4%`** (`233.04 tok/s`, exact `753` tok) with `ALL_PASS=True`.
- **Move 37 Round 6 (Multi-Slot Batched Cold Prefill, Full `c5..c8` Hardware NAX Verify, Split Lazy KV + Eager Scratch, Spin-Then-Wait & Zero-Xcode Portability):**
  - **Multi-Slot Batched Short-Prompt Cold Prefill (`prefill_batch_cold` + `logits_mode=3` + Zero-Penalty `TokGuard` Burst Coalescing):** Packs `2..8` simultaneous cold short prompts (`plen <= 256`, `sum <= 2048`, no prefix hit) into ONE 48-visit GPU pass using `VarSlotLayout` + last-row hidden-state gather + deferred per-slot `pending_obs_list[s]` (`0.00 ms` penalty on `c1`), slashing cold `c4` TTFT **`2.20×–2.33×`** (`588 -> 252–267 ms`) and cold `c8` TTFT **`3.1×–11.1×`** (`1,015–3,559 -> 320–338 ms`, `0.5 ms` cross-stream spread!).
  - **Hardware-Tuned `c5..c8` Verify (`INK_C8_MAX_M=48` Hardware NAX on M5 Max 40C / `INK_C8_MAX_M=32` Zero-Spill `grp4` on M5 Ultra 80C, `INK_MOE_NAX_MIN_M=33`, `prop_k=7` DFlash2):** Widened `logits_buf` (`32 -> 64` rows), `argmax_buf`, and Zero-RSS GPU Top-K offsets inside idle `moe_mid` (`0 MB` extra RAM). Controlled 4-way live HTTP A/B on both chips proved **`INK_C8_MAX_M=48` + `MOE_NAX_MIN_M=33`** lifts M5 Max `c8 T=0.0` to **`270.72 agg / 384.25 sum_dec`** (`+89.6%`, `3/3` exact `c1==c8`) and `c8 T=0.6` to **`260.07 agg / 369.68 sum_dec`** (`+87.3%`), while on 80-core M5 Ultra **`INK_C8_MAX_M=32`** stays in fast zero-spill `grp4` and wins by **`+5.9%`** over `M=64` NAX (`395.88 agg / 508.20 sum_dec` at `c8 T=0.0`, `184.8–185.6 ms` TTFT; `351.98–358.62 agg / 495.94 sum_dec` at `c8 T=0.6`, `186.6–187.2 ms` TTFT).
  - **Split Lazy `kv_arena` (16 GiB slabs -> `2` slabs instead of `10`) + Eager `scratch_arena` (`commit_and_first_touch`) + `15 ms` P-core Spin-Then-Wait (`mm_cmd_wait_ticket`) + Zero-Xcode `start.sh` Runtime `.metal` Fallback & `caffeinate -dims`:** Eliminates cold-start scratch page-fault stalls while preserving `+0.00 GiB` unused KV RSS (`19.22–19.49 GiB` peak, `0.0 MB` swap), lifting Thinking to **`175.92 tok/s`** and ensuring out-of-the-box portability across both Xcode and CLT-only Macs.
- **Move 37 Round 4 (Lossless NVFP4 DFlash2 + Barrier-Wave Elimination + Single-Chunk 8K Prefill):**
  - **Lossless 5-Layer Block-8 DFlash2 Drafter (`metal/dflash2_kernels.metal`, `src/weights.hpp`, `src/engine.hpp`):** Auto-detects NVFP4 DFlash2 checkpoints (`--dflash2-dir` / `<model_dir>/dflash2` / sibling fallback, with zero-config fallback to embedded DSpark). Decodes & packs all 37 NVFP4 linear matrices directly to `Q4_G64` on 16 CPU threads (`< 0.1s`, zero BF16 temporary buffer), keeps `predecessor_codebook`/`successor_codebook` in native NVFP4, gathers the `42.5 MB` SLC-resident `32K` shortlist `q4_unembed_32k`, runs triple-fused `df2_conv_res_norm_sk` (SK reduce + grouped 2-tap conv + residual + RMSNorm), block-shared SWA-2048 `df2_attn`, deferred zero-overhead `encode_dflash2_observe`, and extracts zero-extra-cost multi-branch trees (`BR=2`) from the full `16×16` bilinear selector transition matrix (`df2_edges_nvfp4`).
  - **Metal Barrier-Wave Elimination (`786 -> 629` waves at `B=8` (`-157` waves), `1,738 -> 869` waves at 8K prefill (`-869` waves)):** Fused `ink_conv_qkv_prep` (`-48` barriers), threadgroup-staged `ink_gemv_bf16_o_sconv_b1/mb` (`-48` barriers, `256/256` bit-exact), `ink_ctrl_apply_norm_qkv` (`-24`), `ink_ctrl_apply_norm` at `M≥6` (`-24`), `ink_loop_messages_norm` (`-2`), and `ink_moe_combine_mlp_sconv_prefill` (`-48` barriers & `-1.82 GB`/4K DRAM). Confirmed via ablation (`485` waves `-301` cut) that preserving high TG occupancy across all 80 M5 Ultra cores beats low-occupancy single-TG fusions.
  - **Prefill Breakthrough (`7,194 tok/s` raw 8K / `6,818 tok/s` raw 16K):** Single-buffered `8 KB` `BM=64` NAX MoE (`nax64_sb`, 4 TGs/core), far-past zero-`rel_proj` loop + `fast::exp2` in `ink_attn_prefill_flash_nax`, chunk-4 zero-spill grouped MoE (`grp4`), and single-chunk `MAX_M=8192` (`SWA_RING=9216`) halving 8K weight DRAM reads (`36.4 -> 18.2 GiB`) and barrier waves.
- **Move 37 Rounds 1–3 (Bare-Metal Looped Transformer, Exact Arena Sizing, Magic-FP16 Q4 Half-NAX & Adaptive Tree Verify):**
  - Bare-metal 48-visit looped transformer with banded-sink NAX Flash Attention (`BQ=32, BK=64, D=128`, `<16 KB` zero-`smQ` 2x occupancy), hybrid NVFP4 + MXFP8 MoE, embedded Block-8 DSpark drafter, exact `MetalArena` sizing hints, zero-extra-pass `BR=2` Bayes-optimal speculative tree pruner, exact Leviathan-Chen `T>0` verifier, and `c4` concurrent batching (`c4_max_m=32`).

### Before / After Verified Benchmark Table

| Metric | Control 0 / Baseline | M5 Max Move 37 R7 (`c16`) | M5 Ultra Move 37 R7 (`c16`) | M5 Ultra Move 37 R8 (**3-Bucket Wave MoE + `nax128_bk128` + `c32`**) |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start** | 17.50 s | 2.90–2.93 s wall | 3.11 s wall (`1.91 s` load, 16 slots) | **3.78 s wall (`1.89 s` load, 32 slots)** |
| **Cold / Peak RSS / Swap** | 20.12 GiB | 19.24–19.71 GiB / 0.0 MB | 19.26–19.78 GiB / 0.00 MB | **19.31 / 19.97 GiB (`32` slots!) / 0.00 MB / 0 IOGPU errs** |
| **Raw `M=8` / `M=32` / `M=128` Verify** | — | — | 21.36 / 45.03 / 78.40 ms | **20.09 (`+6.3%`) / 40.17 (`+12.1%`) / 65.92 ms (`+18.9%`)** |
| **`c1` `T=0.0` Median / Peak** | 78.2 tok/s | 135.91 / 197.87 tok/s | 164.24 / 220.74 tok/s | **158.45 / 213.10 tok/s** (`68.4 ms` TTFT) |
| **`c1` `T=0.0` `file_edit` (8-gram)** | — | 233.04 tok/s | 306.24 tok/s | **228.77 tok/s (PASS)** |
| **`c1` `T=0.6` Median / Peak** | 80.1 tok/s | — | 148.12 / 222.86 tok/s | **156.96 (`+6.0%`) / 226.57 tok/s** |
| **Thinking Mode (`T=0.0` / `T=0.6`)** | — | — | 208.08 / 197.60 tok/s | **196.60 / 204.95 tok/s (`+3.7%` `T=0.6`, PASS)** |
| **`c4` `T=0.0` Agg / Sum / TTFT** | 126.8 tok/s | 234.55 / 351.50 | 281.14 / 408.68 / `144.2 ms` | **266.57 / 375.54 / `120.2 ms` (`-16.6%` TTFT)** |
| **`c4` `T=0.6` Agg / Sum / TTFT** | — | 222.07 / 333.15 | 254.94 / 387.66 / `154.0 ms` | **257.95 / 368.98 / `120.9 ms` (`-21.5%` TTFT)** |
| **`c8` `T=0.0` Agg / Sum / TTFT** | — | 325.61 / 432.99 / `307 ms` | 402.44–410.90 / 543.33–554.80 / `201.7 ms` | **424.57 (`+3.3%`) / 578.36 (`+4.2%`) / `196.8 ms`** |
| **`c8` `T=0.6` Agg / Sum / TTFT** | — | 287.33 / 412.37 | 378.75 / 532.49 / `199.3 ms` | **398.87 (`+5.3%`) / 576.53 (`+8.3%`) / `196.8 ms`** |
| **`c16` `T=0.0` Agg / Sum / TTFT** | — | 472.24 / 648.79 / `451 ms` | 570.27 / 781.37–798.00 / `283.1 ms` | **682.21 (`+19.6%`) / 977.66 (`+22.5%`) / `236.6 ms` (`-16.4%`)** |
| **`c16` `T=0.6` Agg / Sum / TTFT** | — | 387.40 / 536.11 / `514 ms` | 535.30–545.10 / 695.16–743.60 / `281.1 ms` | **590.78 (`+10.4%`) / 866.70 (`+16.6%–24.7%`) / `239.2 ms`** |
| **`c32` `T=0.0` Agg / Sum / TTFT** | — | *(16-slot max)* | *(16-slot max)* | **1,022.21 / 1,409.28 / `426.1 ms` (NEW 32-SLOT!)** |
| **`c32` `T=0.6` Agg / Sum / TTFT** | — | *(16-slot max)* | *(16-slot max)* | **878.47 / 1,276.58 / `324.4 ms` (NEW 32-SLOT!)** |
| **4K Cold Prefill (HTTP / Raw C++)** | — | 2,867.3 tok/s | 6,396.9 / 6,959.2 tok/s | **6,530.3 (`+2.1%`) / 7,182.8 raw tok/s (PASS)** |
| **8K Cold Prefill (HTTP / Raw C++)** | — | — | 6,767.9 / 7,086.2 tok/s | **7,009.0 (`+3.6%`) / 7,339.4 raw tok/s (PASS)** |
| **16K Cold Prefill (HTTP / Raw C++)** | — | 2,713.8 tok/s (`3/3` Needle) | 6,527.7 / 6,726.9 tok/s (`3/3`) | **6,765.5–6,776.7 (`+3.7%`, `3/3` Needle PASS)** |
| **4K / 16K Warm Prefix TTFT** | 921.6 ms | 84–88 ms / 86–102 ms | 68.4 ms / 75.2 ms | **63.5 ms (`-7.2%`) / 73.2 ms (PASS)** |
| **Exact Parity & API Suite** | — | `128/128` / `0.000000` / PASS | `128/128` / Runtime `.metal` / PASS | **`128/128` AR==DFlash2 / `0.000000` `nax128_bk128` / `c1==c4` EXACT / Runtime `.metal` PASS / OpenAI+Anthropic NS+SSE PASS** |

---

## 4. Acknowledgements & Credits

The Move 37 Rounds 4–8 breakthroughs in this engine build directly on open research, benchmarks, and architectural insights shared by the Apple Silicon & speculative decoding community:

- **`@LazyLocalLLM`**, **`@u1tra_instinct`**, and **`@ashxhart`** — Padded `LDS=136` `BM=128 BN=64 BK=128` 8-SG NAX MoE tiling with software-pipelined DRAM prefetch across `op.run` inspiring our `ink_moe_{gu,down}_{nvfp4,mxfp8}_nax128_bk128` prefill super-kernels (`0.000000` bit-identical to `nax64_sb`).
- **Yaniv Leviathan, Matan Kalman, Yossi Matias** (`arXiv:2211.17192`) & **Charlie Chen et al.** (`arXiv:2302.01318`) — Lossless stochastic speculative decoding acceptance/residual-resampling foundation for our exact `T>0` multi-branch verifier.
- **Tri Dao** (`arXiv:2307.08691`) — FlashAttention-2 online-softmax tiling foundation for our `BQ=32 BK=64` 2-barrier NAX FlashAttention kernel.

- **`bleugreen` / `jundot` (`oMLX` PR `#6203`)** — Zero-RSS GPU Batched Top-K sampling design inspiring our `ink_topk_f32_stage1/stage2` `moe_mid`-aliased batched Top-K kernels ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203)).
- **`@youssofal` / `@haxlys_JH` (MTPLX `v3.1.0`)** — Neutral-default sampling fast-path recognition (`min_p=0, repetition_penalty=1.0, logit_bias={}` staying on batched GPU fast-path) and Splash `1.8.0 → 1.8.1` counterbalanced ABBA benchmark methodology ([X post](https://x.com/haxlys_JH/status/2132417155832611180) · [`incoai/splash`](https://github.com/incoai/splash)).
- **`incoai` / `z-lab`** — Original Block-8 **DFlash2** drafter architecture and weights ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)).
- **`@grantoverton`** — NVFP4-4/6 DFlash2 drafter checkpoint, `32K` vocabulary shortlist, and TensorFold Metal DFlash2 reference architecture ([X post](https://x.com/grantoverton/status/2127855259871740181) · [`grant-ai/Inkling-2-Mini-EXL3-Liberated`](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-Liberated) · [`grantoverton/TensorFold-pr`](https://github.com/grantoverton/TensorFold-pr)).
- **`@CerebralCoding_`**, **`@ddalcu`**, and **`@ivanfioravanti`** — `mlx-serve` `v26.11.4` M5 Ultra DFlash2 benchmarks, grouped MoE tuning, and far-past zero-`rel_proj` attention loop past `R=1024` ([`@CerebralCoding_` X post](https://x.com/CerebralCoding_/status/2126230441187213370) · [`@ddalcu` X post](https://x.com/ddalcu/status/2126119551980949820) · [`ddalcu/mlx-serve v26.11.4`](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.4) PRs `#1331`, `#1337`, `#1338` · [`github.com/CerebralCoding`](https://github.com/CerebralCoding)).
- **`@VTX_727`** — Metal barrier-wave elimination insights on Inkling-2-Mini's 48-visit looped transformer ([X post](https://x.com/VTX_727/status/2129959061118468563)).
- **Optimization Methodology Skills:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## 5. Build, CLI Flags, Environment Variables & Usage

### Build & Isolated Python Setup (`uv`)

```bash
# 1. Build precompiled .metallib, native C++20 inkling2-mini-http, dylib, and test binary
make -j8 all

# 2. Create an isolated Python environment with uv (used by tokenizer_helper.py / optional server.py fallback)
uv venv .venv
uv pip install -e .
```

### Start, Stop & Check Status

```bash
# Start local background server (native C++20 build/inkling2-mini-http on port 8001; auto-detects DFlash2)
./start.sh start   --model-dir "$HOME/models/thinking-machines/Inkling-2-Mini"   --port 8001

# Optional: fall back to the legacy Python FastAPI server
INKLING_USE_PYTHON_SERVER=1 ./start.sh start --port 8001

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
| `INKLING_USE_PYTHON_SERVER` | `0` | Set `1` to launch legacy Python `server.py` instead of native C++20 `build/inkling2-mini-http` |
| `INK_MAX_SLOTS` | `32` (`>=256 GiB`) / `16` (`>=96 GiB`) / `8` (`>=60 GiB`) / `4` | Concurrent continuous-batching slots (`4..32`) with split lazy `kv_arena` |
| `INK_HETERO_BATCH` | `1` | Enable Move 37 Two-Regime Global-Max Heterogeneous Per-Stream Bayes Packing (`0` = uniform) |
| `INK_SPLIT_MOE` / `INK_SPLIT_GRP_MAX` | `1` / `4` | Enable Move 37 3-Bucket Concurrent Wave MoE (`c<=4` FP32 `grp4`, `5..16` `nax16_db`, `>16` `nax64_sb`) |
| `INK_PREFILL_NAX128` | `1` | Enable `BM=128 BN=64 BK=128` padded `LDS=136` 8-SG software-pipelined prefill MoE (`0.000000` parity) |
| `INK_MOE_NAX_MIN_M` | `24` (Ultra) / `23` (Max) | Crossover from `grp4` (`M < min_m`) to 3-bucket concurrent wave MoE (`min_m <= M <= 256`) |
| `INK_CTRL_NAX_MIN_M` | `6` | Min `M` (`6..16`) for single-instruction zero-barrier NAX controller mix (`ink_ctrl_apply_nax_m16`) |
| `INK_DF2_PREFILL_WIN` | `512` | Prefill DFlash2 context observe window (`64..2056`; `4×` faster prefill observe) |
| `INK_GPU_TOPK` | `1` | Enable Zero-RSS Hybrid GPU Batched Top-K `T>0` (`0` = 16-wide NEON CPU only) |
| `INK_NGRAM` | `1` | Enable lossless greedy escalating 8-gram prompt-lookup hybrid (`0` = disable) |
| `INK_DFLASH2_DIR` | auto-detect | Optional external DFlash2 drafter directory |
| `INK_NO_DFLASH2` | `0` | Set `1` to disable external DFlash2 and fall back to embedded DSpark |
| `INK_DF2_FULL_VOCAB` | `0` | Set `1` to score full 200K vocab in DFlash2 instead of 32K SLC shortlist |
| `INK_MAX_TREE_BR` / `INK_MAX_TREE_B` | `3` (Ultra) / `2`, `8` | Adaptive multi-branch speculative tree controls (`INK_TREE_PENALTY_MS` tunes branch penalty) |
| `INK_C4_MAX_M` / `INK_C8_MAX_M` / `INK_C16_MAX_M` / `INK_C32_MAX_M` | `32` / `64` / `128` / `256` (Ultra) | Max batched verify tokens across concurrent streams |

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
