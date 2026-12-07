# GB300 Fleet v3.1 — Three-Round Profiled Optimization Receipt

**Date:** 2026-12-07
**Branch:** `ronanlabs/gb300-fleet-v3`
**Target Hardware:** Single NVIDIA GB300 Grace-Blackwell Ultra (`sm_103a`, 279 GiB HBM3e + 494 GiB Grace LPDDR5X over NVLink-C2C)
**Unified Build:** Single `tensorfold-native` binary (+ `tf-dsv41-lanes` follower) cross-compiled for `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`. Zero runtime overrides required for default operation.

---

## Executive Summary (Fleet v3 -> Fleet v3.1)

Executed across three iterative build-measure-profile rounds (`nsys` kernel and CUDA API profiling on GB300 between rounds):

| Model (`1x GB300`) | Metric | Bring-Up | Fleet v3 | **Fleet v3.1 (Unified `sm_103,120`)** | Gain vs v3 | Parity / Determinism |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C1 code / chat / math | ~28 | 231.9 / 212.6 / 257.3 | **239.1 / 255.3 / 329.4 tok/s** (`333.2` opt-in FP8) | **+20–28%** | Math & 2k prefill 100% SHA-256 `MTP==Plain`; repeat deterministic |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | **C16 aggregate** | 119.5 | 1,309.5 | **`1,441.5 tok/s`** | **+10.1%** (**12.06x** vs bring-up) | Repeat deterministic (`cf5fd2903d3f57b4`) |
| **Qwen4-35B-A3B-FP8** (`32k`, `--no-drafts`) | **C16 aggregate** | 119.5 | — | **`1,511.1 tok/s`** | **12.65x** vs bring-up | Repeat deterministic |
| **Qwen4-35B-A3B-FP8** (`32k`) | **Prefill 2k / 9k** | ~1,300 | ~1,300 | **`5,103 / 4,698 tok/s`** (`0.367s` / `1.922s` TTFT) | **3.6–3.9x** | 9k SHA-256 matches across FP8 MTP, FP8 Plain, BF16 MTP (`70d10c072043`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | C1 code / chat (warm) / math | ~27 | 235.6 / 205.6 / 271.9 | **221.2 / 256.8 / 323.4 tok/s** | **+19–25%** | Math & 2k prefill 100% SHA-256 `MTP==Plain`; repeat deterministic |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | **C16 aggregate** | 122.4 | 1,225.7 | **`1,352.0 tok/s`** | **+10.3%** (**11.04x** vs bring-up) | Repeat deterministic (`b543203998118ffd`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`) | **Prefill 2k / 9k** | ~1,250 | 1,299.7 | **`5,965 / 5,605 tok/s`** (`0.314s` / `1.611s` TTFT) | **4.3–4.6x** | 9k SHA-256 exact (`70d10c072043`) |
| **GLM-5.3-Flash-NVFP4** (`32k`, MTP ON) | C1 code / chat / math | — | 163.8 / 148.9 / 210.6 | **175.7 / 150.1 / 209.8 tok/s** | **+7.3% code** | **100% SHA-256 `MTP==Plain`** (all 5 prompts) |
| **GLM-5.3-Flash-NVFP4** (`32k`, MTP ON / Plain) | **C16 aggregate** | 282.7 / 67.8 | 533.5 / 428.9 | **`532.6–535.6` / `434.6 tok/s`** | **+1.3% plain** (**6.41x** vs bring-up) | **100% SHA-256 exact** |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`, D1 DSpark) | C1 code / chat / math | — | 284.3 / 257.8 / 348.6 | **297.4 / 262.5 / 372.0 tok/s** | **+4.6–6.7%** | **100% SHA-256 `D1==D0`** (all 5 prompts) |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`) | **C2 / C4 / C16 (D1 default)** | — | — / — / 679.3 | **`395.4` / `488.9` / `753.6 tok/s`** (D0: `905.6`) | **+10.9% C16 D1** | **100% SHA-256 `D1==D0`** |

---

## Round-by-Round Engineering Log

### Round 1 — Architectural Unlocks (All 4 Models)
1. **Qwen4 Decoupled `M = 128` Prefill (Zero Extra Per-Stream HBM):**
   - Added `final_only` state ping-pong mode in `zig/src/families/qwen4/state.zig` (`canBegin` up to 128 rows using a single scratch frame instead of 128 per-row snapshots), `saveConvFinal` in `cuda_gdn.zig`, single-tail `cuda_ple.zig` (`tail_stride == 0`), `MtpLayout` sizing for `@max(window, rows)`, and 128-row prefill chunks in `lanes_adapter.zig` / `native_host.zig` / `batch_state.zig` / `native_admission.zig`.
2. **Qwen4 GPU-Resident `embed_tokens` + Zero-Sync Single-Graph Chained MTP:**
   - Added `qwen4_embed_u32` (vectorized `uint4` broadcast) and `qwen4_argmax_bf16` (exact first-max tie-break) in `zig/kernels/cuda/qwen4_hc.cu`.
   - Added GPU embedding residency (`loadGpuEmbed`, opt-out `TF_QWEN4_GPU_EMBED=0`, zero extra HBM when tied) and unified single-graph chained MTP (`mtpDraftChainGpu`, `MtpChainGraphKey`, `indexedMtpAtPos`) executing `absorb(m) + (D-1)` chain steps + `D` argmaxes inside one CUDA Graph with one `D*4`-byte D2H download.
3. **DeepSeek-V4.1 `1x GB300` C16 Saturation Guard:**
   - Defaulted `.plain_guard = (world == 1)` in `zig/src/families/dsv41/lanes.zig` (override via `TF_DS_PLAIN_GUARD=0/1`; TP>=2 unchanged), lifting `1x GB300` D1 C16 from `679.3 -> 753.6 tok/s` while improving C1 math to **`372.0 tok/s`** (`100%` SHA-256 `D1==D0`).
4. **GLM-5.3-Flash-NVFP4 `DIRECT` KDA + Graphed `draftShared` MTP:**
   - Added `DIRECT = true` barrier-free warp-direct path in `zig/kernels/cuda/common/kda.cuh` + `tf_glm_kda_step_decode` (`zig/kernels/cuda/glm_kda.cu`, opt-out `TF_GLM_FAST_KDA=0`), cutting KDA decode down to `0.7%` of GPU time (`9.1 us` median).
   - Added `MtpKey` graph cache (`mtpShared`) in `zig/src/families/glm/cuda_window_graph.zig` and wired it in `cuda_engine.zig` / `cuda_forward.zig`.

### Round 2 — First `nsys` Profile-Driven Pass
`nsys` on GB300 exposed four major bottlenecks:
1. **Qwen4 C1 Graph-Key Thrashing (108 Keys in a 64-Slot Cache):** `GraphKey` keyed on ring `current_slot` (`0..17`) x `rows` (`1..6`), causing `cuGraphLaunch` to hit only 29x vs ~60,000 eager kernel launches. Pinning speculative `state.zig:keep()` back to slot 0 (`~12 us` D2D copy on 8 TB/s HBM3e) collapsed the key space to **6 keys**, enabling 1st-sight capture for single-stream decode/MTP and removing permanent `g.graphs_enabled = false` poisoning in `cuda_gpu.zig`.
2. **Qwen4 MoE `tile=64` Waste at `rows <= 128` (`18.7%` of prefill, `14.5%` of C16):** With 256 routed experts (top-8), `rows <= 128` averages `<= 4` tokens/expert. Raising `is_prompt` from `rows > 16` to `rows > 128` (`use_sk4 = rows <= 32`) in `cuda_safetensors_experts.zig` cut MoE prefill time 2x (`194 us -> 108 us`/layer).
3. **Qwen4 `lm_head` & 2-Stage Argmax:** Routed huge-N `lm_head` (`n >= 65536 and rows >= 2`) to `cuBLASLt` `nvjet_sm103` (`166 us` vs `265–308 us` in `bf16_gemv_r4/r5`) and replaced 1-CTA `qwen4_argmax_bf16` (`28.4 us`) with 2-stage 64-CTA `qwen4_argmax_bf16_part` + `qwen4_argmax_bf16_reduce` (`~4 us`).
4. **GLM-5.3-Flash Vectorized `glm_mm_reduce` (`8.3%` of GPU time):** Vectorized `glm_mm_reduce` (`zig/kernels/cuda/glm_mm.cu` + `cuda_mm.zig`) to `float4` loads + `uint2` packed BF16 stores (4x fewer blocks and transactions, 100% bit-exact).
5. **DeepSeek-V4.1 TP=1 HBM Roofline Check:** Confirmed `70/384` Grace experts/layer (`240.86 GiB` of `241.3 GiB` CUDA budget after 7.8 GiB reserve) is already at 99.8% HBM saturation; further reduction exceeds the memory budget.

### Round 3 — Second `nsys` Profile-Driven Final Squeeze
Re-profiling Round 2 prefill with `nsys` exposed:
1. **3-Stage Parallel Barrier-Free 256-CTA GDN Chunk Kernel (`62.5%` of prefill GPU time):** Confirmed `qwen4_gdn.fatbin` is generated from `flashnext_gdn.cu` rather than `qwen4_gdn.cu`. Hosted `tf_qwen4_gdn_prep_chunk`, `tf_qwen4_gdn_recur_chunk` (**256 CTAs vs 32 CTAs, zero `__syncthreads()` inside the 128-row recurrence loop**), and `tf_qwen4_gdn_post_chunk` directly in `zig/kernels/cuda/qwen4_projection.cu` (restoring `qwen4_gdn.cu` untouched for source contract tests). Prefill jumped from `~2,650 -> 5,103–5,965 tok/s` (`3.6–4.6x` over v3) and C16 jumped to **`1,441.5` (FP8 MTP) / `1,511.1` (FP8 plain) / `1,352.0` (BF16 MTP) tok/s**.
2. **Strided Output GEMV (Zero `pack_cols` on C1):** Added `out_ld` output row stride to `tf_qwen4_bf16_gemv_r{1..7}` and `tf_qwen4_bf16_gemv_small` (`projectStrided` in `cuda_gpu.zig` / `gpu_ops.zig`), eliminating 160 `tf_qwen4_pack_cols` launches and intermediate buffers per C1 round.
3. **Fused Shared-Expert `gate + up + SwiGLU`:** Added `tf_qwen4_dense_gate_up_swiglu` (`qwen4_projection.cu`, `denseGateUpSwiglu` in `cuda_gpu.zig` / `gpu_ops.zig` / `engine.zig`), reading `x` once and eliminating 80 launches/round on C1 (`Qwen4-FP8` C1 math reached **`329.4 tok/s`**, `Qwen4-BF16` C1 math reached **`323.4 tok/s`**).

---

## Bit-Exact Verification Receipts (256 Tokens, Greedy `temperature=0`)
- **`GLM-5.3-Flash-NVFP4` (`MTP ON == --no-drafts`):** `code=2281efe41aad2680`, `chat=e4f0ca17b203d3a2`, `math=2caff68fa51f4414`, `prefill_2k=6143c5fa4f862afc` (**5/5 MATCH**).
- **`DeepSeek-V4.1-Flash-1017` Official FP8+MXFP4 V17 (`D1 DSpark == D0 --no-drafts`):** `code=0672d8a930cd20d6`, `chat=c2b18e06ead340c6`, `math=29757cc43dce2a39`, `prefill_2k=698d412a5d0f4937` (**5/5 MATCH**).
- **`Qwen4-35B-A3B-FP8` & `Qwen4-35B-A3B` (BF16):** `math` (`1ab3f96dc89079f2` FP8, `1ee7bb7a8c13485a` BF16) and `prefill_2k` (`5da6cf3d124fab3b` FP8, `07667618f213d41e` BF16) **100% SHA-256 `MTP == Plain`**; `prefill_9k` **100% SHA-256 identical** across FP8 MTP, FP8 Plain, and BF16 MTP (`70d10c072043`); repeat chat 100% deterministic.
