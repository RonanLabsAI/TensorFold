# GB300 Fleet v3 — Unified Native Binary & Four-Track Speedup Receipt

**Date:** 2026-12-07
**Branch:** `ronanlabs/gb300-fleet-v3`
**Target Hardware:** Single NVIDIA GB300 Grace-Blackwell Ultra (`sm_103a`, 279 GiB HBM3e + 494 GiB Grace LPDDR5X over NVLink-C2C)
**Unified Build:** Single `tensorfold-native` binary (+ `tf-dsv41-lanes` follower for multi-node TP) cross-compiled for `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`.

---

## Executive Summary

Fleet v3 delivers four engineering tracks into **one unified `tensorfold-native` binary** serving all 18+ families (including `Qwen4-35B-A3B` BF16 & FP8, `GLM-5.3-Flash-NVFP4`, and `DeepSeek-V4.1-Flash-1017` Official FP8+MXFP4 V17) with zero runtime overrides required for default bit-exact operation:

| Model (`1× GB300`) | Metric | Bring-Up | Fleet v2 | **Fleet v3 (Unified Binary)** | Gain vs v2 | Parity |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C1 code / chat / math | ~28 | 163.3 / 157.7 / 169.0 | **231.9 / 212.6 / 257.3 tok/s** | **+35–52%** | Math 100% SHA-256 exact (`1ab3f96dc89079f2`) |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | **C16 aggregate** | 119.5 | 890.1 | **`1,309.5 tok/s`** | **+47.1%** (**10.96×** vs bring-up) | Repeat deterministic (`80cb309fcfdd0ea5`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | C1 code / chat / math | ~27 | 156.7 / 154.9 / 162.5 | **235.6 / 205.6 / 271.9 tok/s** | **+33–67%** | Math 100% SHA-256 exact (`279dd50658a75abf`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | **C16 aggregate** | 122.4 | 899.6 | **`1,225.7 tok/s`** | **+36.2%** (**10.01×** vs bring-up) | Repeat deterministic (`f5ce945808bb46a7`) |
| **GLM-5.3-Flash-NVFP4** (`32k`, MTP ON) | C1 code / chat / math | — | — | **163.8 / 148.9 / 210.6 tok/s** | — | **100% SHA-256 `MTP ON == OFF`** (all 3 prompts) |
| **GLM-5.3-Flash-NVFP4** (`32k`, MTP ON) | **C16 aggregate** | 282.7 | 475.6 | **`533.5 tok/s`** | **+12.2%** (**1.89×** vs bring-up) | **100% SHA-256 exact** |
| **GLM-5.3-Flash-NVFP4** (`32k`, `--no-drafts`) | **C16 aggregate** | 67.8 | 93.9 | **`428.9 tok/s`** | **4.57×** (**6.33×** vs bring-up) | **100% SHA-256 exact** |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`, D1 DSpark) | C1 code / chat / math | — | separate branch | **284.3 / 257.8 / 348.6 tok/s** | unified | **100% SHA-256 `D1 == D0`** (all 3 prompts) |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`, D0 plain) | **C16 aggregate** | — | separate branch | **`906.7 tok/s`** (D1: `679.3`) | unified | **100% SHA-256 exact** |

---

## Track-by-Track Engineering Summary & Verification

### Speedup #1 — Qwen4 Native `mtp.layers.0` Lossless Speculative Decode
- Loaded `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, `mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.layers.0` (QSA + MoE), and `mtp.hyper_connection_mixer` for both Full BF16 (31 tensors, fused 3D experts) and Official FP8 (1,565 tensors, 128×128 block-scaled experts).
- Added dedicated CUDA kernels `qwen4_rmsnorm` and `qwen4_mtp_add_streams` (`zig/kernels/cuda/qwen4_hc.cu`), single-pass multi-row BF16 GEMVs `tf_qwen4_bf16_gemv_r5..r7` (`zig/kernels/cuda/qwen4_projection.cu`), CUDA-graphed MTP absorb & chain steps (`MtpGraphKey`), and `plain_streams = 2` + `slot.mtp_ready` gating so C2–C16 batches incur zero MTP prefill/absorb overhead.
- Opt-out escape hatches: `--no-drafts`, `--mtp-drafts 0`, or `TF_QWEN4_MTP=0`.
- Verified live on `1× GB300`: 60–68% token acceptance (`2.3–2.8 tok/round`), boosting C1 by **+33% to +67%** while preserving full C16 throughput.

### Speedup #2 — Qwen4 16-Stream Batched QSA + Fused HC Boundaries
- Wired FlashNext's `_lanes` kernels (`fn_attn_prep_lanes`, `fn_qsa_pool_lanes`, `fn_qsa_scores_lanes`, `fn_qsa_select_lanes`, `fn_attn_chunks_lanes`, `fn_attn_merge_lanes`) into Qwen4 (`zig/src/families/qwen4/cuda_attention.zig`, `cuda_gpu.zig`), reducing 10 QSA attention layers across 16 streams from **1,120 → 70 kernel launches per step**.
- Fused `hc_norm` into a 2-barrier reduction (`qwen4_hc_norm_fused`), fused `hc_activation(low)` into small-N down GEMV (`tf_qwen4_bf16_gemv_small_hc`), and fused `hc_activation(injection=1)` into branch writeback (`qwen4_hc_writeback_fused`), eliminating **161 launches per step**.
- Verified **100% SHA-256 bit-exact** (`--no-drafts` baseline vs batched QSA + fused HC: `07a7423f5f958904` BF16, `bad76890a49cd483` FP8). Combined with Speedup #1's prompt-cache & graph tuning, C16 reached **`1,309.5 tok/s`** (FP8) and **`1,225.7 tok/s`** (BF16).

### Speedup #3 — Unified Binary (`DeepSeek-V4.1 V17` + `GLM-5.3-Flash` Turbo)
- Ported `DeviceBuffer.allocHostMapped` (pinned NVLink-C2C zero-copy overflow) and bumped `core/draft_depth.zig` `max_rows` from `32 → 64`.
- Integrated the complete `dsv41` family (68 Zig files + 6 CUDA kernels `dsv41_{ops,torch,rdma,experts_par,fp8,mxfp4_experts}`, with `.native_fp = true` for `sm_103a` / `sm_120a`) into `tensorfold-native` and added the `dsv41-lanes` build step for multi-node TP followers. Added `v1.3.10` `placementWeightBytes` admission hook so single-GB300 Grace-overflow checkpoints (235.2 GiB HBM3e + 50.3 GiB Grace NVLink-C2C) admit cleanly.
- Ported GLM-5.3-Flash single-rank turbo optimizations without affecting `Full GLM-5.3 TP=2` or Stage 3a/3b/3c tail pipeline guards: `shared_rows = 64`, single-launch multi-row `tf_glm_top1`, single-sync batched greedy `verifyShared` (16 syncs → 1), shared plain C16 for `--no-drafts`, and batched `draftShared` MTP across up to 16 streams.
- **Bit-exact SHA-256 proofs (all prompts, 256 tokens greedy):**
  - `GLM-5.3-Flash-NVFP4` (`MTP ON == --no-drafts`): `code=2281efe41aad2680`, `chat=e4f0ca17b203d3a2`, `math=2caff68fa51f4414`.
  - `DeepSeek-V4.1-Flash-1017` Official FP8+MXFP4 V17 (`D1 DSpark == D0 plain`): `code=0672d8a930cd20d6`, `chat=c2b18e06ead340c6`, `math=29757cc43dce2a39`.

### Speedup #4 — `sm_103a` `tcgen05` / `cuBLASLt` FP8×FP8 Evaluation (`TF_TCGEN05_FP8=1`)
- Extended `zig/src/cuda/cublaslt.zig` (`CUDA_R_8F_E4M3`, per-tensor device scales, `fast_accum`) and `zig/src/cuda/vit.zig` (`Gemms.runFp8`), added dynamic BF16→FP8 E4M3 quantization kernels (`tf_qwen4_absmax_bf16`, `tf_qwen4_quant_bf16_to_fp8`) and lazy weight FP8 caching in `qwen4/cuda_gpu.zig` behind opt-in `TF_TCGEN05_FP8=1` (default OFF).
- **Measured on `1× GB300` (`Qwen4-35B-A3B` BF16, `--no-drafts`):**

| Workload | Default BF16 `cuBLASLt` | Opt-in `TF_TCGEN05_FP8=1` | Delta |
|---|---:|---:|---:|
| Prefill 2k (`2,599` tok) | **1,247.0 tok/s** (`2.084s`) | 1,118.3 tok/s (`2.324s`) | -10.3% |
| Prefill 4k (`5,159` tok) | **1,290.8 tok/s** (`3.997s`) | 1,158.4 tok/s (`4.453s`) | -10.3% |
| Prefill 8k (`10,279` tok) | **1,299.7 tok/s** (`7.909s`) | 1,160.5 tok/s (`8.857s`) | -10.7% |
| C16 decode (`16×256` tok) | **1,181.9 tok/s** (`3.466s`) | 1,118.3 tok/s (`3.663s`) | -5.4% |

- **Roofline conclusion:** Execution was clean and 1-token prefill hashes matched (`b344d80e24a36799`), but at Qwen4's `M = 16` chunk width on GB300's 8 TB/s HBM3e, dynamic activation quantization (`~12–15 µs`/GEMM) plus `128×128` `tcgen05` M-tile padding outweighs the 2× weight bandwidth reduction. Keeping `TF_TCGEN05_FP8=1` opt-in (default OFF) preserves both peak speed and BF16 bit-exactness while providing a reusable `cuBLASLt` FP8 infrastructure for future `M >= 128` prefill engines.
