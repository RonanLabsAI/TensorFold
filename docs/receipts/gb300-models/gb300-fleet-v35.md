# GB300 Fleet v3.5 — Multi-Round Profiled & 2x Council-Audited Optimization Receipt

**Date:** 2026-12-08
**Branch:** `ronanlabs/gb300-fleet-v3`
**Target Hardware:** Single NVIDIA GB300 Grace-Blackwell Ultra (`sm_103a`, 256–279 GiB HBM3e + Grace LPDDR5X over NVLink-C2C)
**Unified Build:** Single `tensorfold-native` binary cross-compiled for `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`. Zero GB300 runtime overrides required for default operation; every optimization preserves opt-out environment flags and `sm_120`/`sm_121` invariance.

---

## Executive Summary (Fleet v3.2 -> v3.3b -> v3.4 -> v3.5 Unified `sm_103,120`)

All numbers below for **v3.5** were measured directly on the final unified `-Dsm=103,120` binary with **zero runtime overrides**:

| Model (`1x GB300`) | Metric | Fleet v3.2 (`d0487a76e`) | Round 1 (v3.3b) | Round 2 (v3.4) | **Fleet v3.5 (Unified `sm_103,120`)** | Gain vs v3.2 | Parity / Determinism |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C1 code / chat / math | 227–297 / 235–261 / 369 | 264 / 256 / 363–390 | 267.3 / 262.3 / 388.2 | **`370.9 / 319.7 / 411.7 tok/s`** | **+25–63% code, +22% chat, +11.7% math** | Repeat deterministic (`931fe95f2e63af2a`) |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C2 / C4 | 321.9 / — | — / 638.9 | 380.2 / 649.5 | **`425.7 / 698.4 tok/s`** (`213.8 / 174.7` med) | **+32.2% C2** | Repeat deterministic |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | **C16 aggregate (256t)** | 1,487.8 | 1,574.4 | 1,917.6 | **`1,952.2 tok/s`** (`122.2` med/stream) | **+31.2%** | Repeat deterministic |
| **Qwen4-35B-A3B-FP8** (`32k`) | **Prefill 2k / 9k / 16k** | 6,823 / 8,608 / 8,767 | 7,006 / 9,473 / 9,518 | 10,433 / 15,103 / 16,298 | **`11,161 / 15,851 / 16,552 eff_tok/s`** (`0.234s / 0.811s / 1.395s`) | **+63.6% / +84.1% / +88.8%** | `TF_QWEN4_WY_GDN=0` FP32 opt-out: `8,867 / 11,721 / 12,192` |
| **Qwen4-35B-A3B** (BF16, `32k`, default MTP) | C1 code / chat / math | 264.4 / 272.6 / 358.3 | 263 / 286 / 368 | 250.5 / 225.9 / 324.6 | **`348.2 / 288.1 / 352.1 tok/s`** | **+31.7% code, +5.7% chat** | Repeat deterministic (`ef8e55efe0ca8155`) |
| **Qwen4-35B-A3B** (BF16, `32k`, default MTP) | C2 / C4 | — | — | — | **`381.0 / 639.4 tok/s`** (`191.3 / 159.9` med) | — | Repeat deterministic |
| **Qwen4-35B-A3B** (BF16, `32k`, default MTP) | **C16 aggregate (256t)** | 1,423.5 | 1,396.2 | 1,269.7 (PDL=1 reg) | **`1,579.3 tok/s`** (`98.8` med/stream) | **+10.9%** (+13.1% vs v3.3b) | Repeat deterministic |
| **Qwen4-35B-A3B** (BF16, `32k`) | **Prefill 2k / 9k / 16k** | 8,820 / 11,915 / 12,515 | — | 8,949 / 14,748 / 15,944 | **`9,640 / 15,493 / 16,377 eff_tok/s`** (`0.271s / 0.829s / 1.410s`) | **+9.3% / +30.0% / +30.9%** | Repeat deterministic |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, default MTP) | C1 code / chat / math | — / — / 198.8–215.3 | 161.8 / 141.3 / 215.7 | 188.9 / 173.8 / 243.8 | **`190.7 / 174.3 / 243.6 tok/s`** (Plain `115.2`) | **+17.8% / +23.4% / +12.9%** vs v3.3b | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, default MTP) | C2 / C4 / C8 | — | 240.8 / 329.4 / — | 271.6 / 402.7 / 568.7 | **`271.6 / 402.8 / 570.4 tok/s`** | **+12.8% C2, +22.3% C4** vs v3.3b | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1) | **C16 MTP / Plain (256t)** | 455.4 / 466.6 | 560.2 / 634.3 | 743.0 / 702.7 | **`741.4` (MTP) / `703.2` (Plain) tok/s** | **+62.8% MTP / +50.7% Plain** | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1) | Prefill 2k | `0.507s` | — | — | **`0.460s`** (MTP) / `0.620s` (Plain) | **+10.2%** | **5/5 SHA-256 `MTP==Plain`** |
| **DeepSeek-V4.1-Flash-1017** (`65k`, TP=1, Grace C2C) | C1 code / chat / math (D1) | 310.8 / 252.3 / 357.8 | 310.6 / 251.8 / 357.7 | — | **`318.3 / 258.6 / 363.8 tok/s`** (D0 `166–169`) | **+2.4% / +2.5% / +1.7%** | **5/5 SHA-256 `D1==D0`** |
| **DeepSeek-V4.1-Flash-1017** (`65k`, TP=1, Grace C2C) | C2 / C4 / C8 (D1) | 273.8 / 391.9 / — | 294.6 / 456.8 / — | — | **`349.2 / 503.6 / 722.0 tok/s`** | **+27.5% C2, +28.5% C4** | **5/5 SHA-256 `D1==D0`** |
| **DeepSeek-V4.1-Flash-1017** (`65k`, TP=1, Grace C2C) | **C16 D1 / D0 (256t)** | 823.6–980.0 / 1,047.2–1,069.9 | 844–980 / 1,047–1,070 | — | **`1,061.8` (D1) / `1,064.4` (D0) tok/s** (`66.4` med) | **+28.9% vs v3.2a, jitter eliminated** | **5/5 SHA-256 `D1==D0`** |

---

## Engineering Summary Across Rounds 1–3 (v3.3b -> v3.4 -> v3.5)

### 1. GLM-5.3-Flash-NVFP4 (+62.8% C16 MTP, +50.7% C16 Plain, +18–23% C1, 5/5 SHA-256)
- **Batched Multi-Stream Glue & Attention Fusion (`glm_kda.cu`, `glm_glue_attn.cuh`, `mla.cuh`, `torch_ops/argmax.cu`, `cuda/kda.zig`, `glm/{cuda_dsa_block,cuda_glue,cuda_latent,cuda_shared,cuda_state}.zig`):**
  - Eliminated per-stream launch loops in KDA recurrence, MLA/DSA batched decode attention, and argmax sampling across multi-stream shared rounds (`C2..C16`).
  - Added batched `tf_argmax_f32_rows` / `tf_argmax_bf16_rows` (`argmax.cu`) and batched shared-round latent/KDA dispatch.
- **High-Concurrency Plain Guard (`glm/cuda_lanes.zig`):**
  - Added `.plain_streams = 12` (tunable via `TF_GLM_PLAIN_STREAMS`, opt-out `=0`) so saturated `C12..C16` batches skip bandwidth-negative MoE drafting across 288 experts (`k=8`) while preserving full MTP speedups across `C1..C8` (where MTP beats Plain by `1.5–2.1x` at C1 and `+15%` at C8).
- **Empirical A/B Rejected (Not Shipped):**
  - Tested an 8-row-specialized NVFP4 decode kernel (`r8`: `ST=8, U=2, MAX_RN=1`) in `nvfp4_experts.cu` to double occupancy; live GB300 A/B showed the existing 16-row `r16` (`ST=4, U=1, MAX_RN=2`) kernel wins by `+8.4%` at C16 (`740.5` vs `682.8 tok/s`) and `+6–10%` at C1 due to `2x` activation `X` reuse per weight tile. Cleanly reverted.

### 2. Qwen4-35B-A3B FP8 & BF16 (+31.2% FP8 C16, +88.8% FP8 16k Prefill, +31.7% BF16 C1 Code)
- **FP8 Down-Projection Split-K + BF16 Split-K Tuning (`fp8_experts.cu`, `cuda/experts.zig`, `qwen4/cuda_safetensors_experts.zig`):**
  - Wired `tf_fp8_expert_fast_down_bf16_sk4` via `runSplitK` (`dn_sk4_max=8` default; A/B confirmed `dn32` regresses C16 `1,953 -> 1,784`) and raised BF16 `default_sk4_max` from `6 -> 7` to cover full C1 MTP verify batches.
- **Prefill Host Bottleneck Elimination + QSA Tile / Fused Attention (`qwen4/device_weights.zig`, `qwen4/cuda_attention.zig`, `qwen4/state.zig`):**
  - Replaced repeated per-token safetensors lookup and FP8 conversion in `Placed.lookup()` with a per-table `StringHashMapUnmanaged(NgramCache)` shard cache + 256-entry FP8-to-BF16 LUT (eliminating a hidden CPU stall that capped 16k prefill at ~9.5k tok/s; multi-PLE safe).
  - Wired `qsa_tile::scores<8,4>` and `fn_attn_fused` for QSA prefill/decode attention.
  - Added `final_only` frame pinning to slot 0 in `state.zig` for clean CUDA Graph key reuse after prefill.
- **Council #2 Bug Fixes & C1/C16 Kernel Recovery (`qwen4_hc.cu`, `qwen4_projection.cu`, `qwen4/cuda_gpu.zig`, `qwen4/cuda_draw.zig`, `qwen4/lanes_adapter.zig`):**
  - **PLE Launch Fix:** Reverted `cuda_ple.zig` / `qwen4_ple.cu` `grid.y = streams` back to `grid.y = 1` (eliminating a duplicate-CTA write race against the production `flashnext_hc.cu`-generated PLE fatbin).
  - **Host Test Build Fix:** Guarded CUDA-only kernels in `qwen4_hc.cu` with `#ifdef __CUDACC__` so `zig build test-qwen4-host` compiles cleanly.
  - **8-CTA `qwen4_hc_dense_mix_fast`:** Fixed `grid=(1,1)` single-CTA launch (`5.56 us`, 10% of C1) to `__launch_bounds__(32)` with `grid=(rows, (n8 + 31) / 32)` (`8` CTAs at C1, `128` at C16) and unrolled `SS=4` loads.
  - **Dual-Width Batched GDN (`qwen4_gdn_step1_batch_body<THREADS>`):** Exported `tf_qwen4_gdn_step1_batch_1024` (`segs <= 4`, recovering C1 GDN latency) alongside `tf_qwen4_gdn_step1_batch` (`256` threads for `segs > 4`, preserving C16 throughput), dropping the redundant trailing `__syncthreads()`.
  - **Single-Accumulator GEMV + `__ldg(x)` Recovery:** Restored single-accumulator `float acc[R]` + `__ldg(x)` in `qwen4_bf16_gemv_body` and small-batch HC/SwiGLU kernels, recovering BF16 C1 MTP speed.
  - **PDL Default Reverted to Opt-In (`TF_QWEN4_PDL=0` default):** Live A/B showed `PDL=1` regressed Qwen4-BF16 C16 by `-18%` (`1,579 -> 1,270 tok/s`) for negligible FP8 gain; defaulted OFF (opt-in `TF_QWEN4_PDL=1`).
  - **A/B Confirmed Defaults:** `TF_QWEN4_CUBLASLT_MIN_N=65536` beat `4096` on C16 (`1,953.5` vs `1,916.5`); `TF_QWEN4_PLAIN_STREAMS=2` beat `4` on C2 (`406.9` vs `350.9`).

### 3. DeepSeek-V4.1-Flash-1017 (`65k`, TP=1, Grace C2C: +28.9% C16 D1, Zero Jitter, 5/5 SHA-256)
- **Eliminated C16 D1 Jitter (`dsv41/lanes.zig`):**
  - Set `.plain_streams = 12` for `drafting and self.m.world == 1` (tunable via `TF_DS_PLAIN_STREAMS`, opt-out `=0`), eliminating intermittent C16 D1 drafting spikes (`844–980 tok/s`) and locking C16 D1 to **`1,061.8 tok/s`** (within `0.25%` of D0 `1,064.4 tok/s`) while keeping full DSpark speedups across `C1..C8`.
- **Zero-Override Auto-Enable for `sm_103` Low-Free-VRAM MXFP8 Dense (`dsv41/fp8_linear.zig`, `dsv41/model.zig`):**
  - Auto-enabled `dense_mxfp8 = true` (+ 150 MiB BF16 router gate cache) on `sm_103` when `free_vram < 32 GiB` (TP=1 GB300 where the full BF16 dense cache does not fit; opt-out `TF_DS_DENSE_MXFP8=0`). TP=2 (`>= 32 GiB` free) and `sm_120`/`sm_121` (`!gb300`) remain unchanged.
  - Lifted default zero-override TP=1 C16 from `920.7 -> 1,061.8 tok/s` (`+15.3%`), C1 code `272.5 -> 318.3 tok/s` (`+16.8%`), and C2/C4 to `349.2 / 503.6 tok/s`.

---

## Bit-Exact Verification Receipts (256 Tokens, Greedy `temperature=0`, Unified `sm_103,120`)

- **`GLM-5.3-Flash-NVFP4` (`MTP ON == --no-drafts`):**
  - `code=6d7b079f5fdbf813`, `chat=09a167ff743f4a67`, `math=e79d3f8f5f2d6c73`, `chat_repeat=09a167ff743f4a67`, `prefill_2k=6143c5fa4f862afc` (**5/5 MATCH**).
- **`DeepSeek-V4.1-Flash-1017` (`D1 default == D0 --no-drafts`):**
  - `code=2c4b342e46b0a2da`, `chat=9b41d8604aea2cf7`, `math=9dc103b0260bdd46`, `chat_repeat=9b41d8604aea2cf7`, `prefill_2k=698d412a5d0f4937` (**5/5 MATCH**).
- **`Qwen4-35B-A3B-FP8` & `Qwen4-35B-A3B` (BF16):**
  - Repeat chat 100% deterministic (`931fe95f2e63af2a` FP8, `ef8e55efe0ca8155` BF16).
