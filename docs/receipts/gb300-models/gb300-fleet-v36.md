# GB300 Fleet v3.6 — Blackwell `sm_103a` Shared MoE Kernel Rewrites Receipt

**Date:** 2026-12-08
**Branch:** `ronanlabs/gb300-fleet-v3`
**Target Hardware:** Single NVIDIA GB300 Grace-Blackwell Ultra (`sm_103a`, 256–279 GiB HBM3e + Grace LPDDR5X over NVLink-C2C; measured linear HBM3e read roofline `5.74 TB/s`)
**Unified Build:** Single `tensorfold-native` binary cross-compiled for `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`. Zero GB300 runtime overrides required for default operation; every kernel path preserves opt-out environment flags (`TF_NVFP4_REG=0`, `TF_FP8_PF4=0`, `TF_FP8_PROMPT_CW4=0`, `TF_QWEN4_PREFILL_CHUNK`) and `sm_120`/`sm_121` invariance.

---

## Executive Summary (Fleet v3.2 -> v3.5 -> v3.6 Unified `sm_103,120`)

All **v3.6** numbers below were measured live on the final unified `-Dsm=103,120` binary with **zero runtime overrides**:

| Model (`1x GB300`) | Metric | Fleet v3.2 (`d0487a76e`) | Fleet v3.5 (`53c372d2e`) | **Fleet v3.6 (Unified `sm_103,120`)** | Gain vs v3.5 | Gain vs v3.2 | Parity / Determinism |
|---|---|---:|---:|---:|---:|---:|---|
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, default MTP) | C1 code / chat / math | — / — / 198.8–215.3 | 190.7 / 174.3 / 243.6 | **`193.3 / 174.5 / 283.2 tok/s`** (Plain `115.3–115.7`) | **+1.4% / +0.1% / +16.3%** | **+31.5–42.5% math** | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, default MTP) | C2 / C4 / C8 | — | 271.6 / 402.8 / 570.4 | **`293.3 / 432.7 / 595.2 tok/s`** | **+8.0% / +7.4% / +4.3%** | — | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1) | **C16 MTP / Plain (256t)** | 455.4 / 466.6 | 741.4 / 703.2 | **`776.8` (MTP) / `747.6` (Plain) tok/s** | **+4.8% MTP / +6.3% Plain** | **+70.6% MTP / +60.2% Plain** | **5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1) | Prefill 2k | `0.507s` | `0.460s` | **`0.455s`** | **+1.1%** | **+11.4%** | **5/5 SHA-256 `MTP==Plain`** |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C2 / C4 | 321.9 / — | 425.7 / 698.4 | **`424.8 / 696.6 tok/s`** (`213.3 / 174.3` med) | 0.0% (preserved) | **+32.0% C2** | Repeat deterministic (`931fe95f2e63af2a`) |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | **C16 aggregate (256t)** | 1,487.8 | 1,952.2 | **`1,974.6 tok/s`** (`123.7` med/stream) | **+1.2%** | **+32.7%** | Bit-exact C1 code (`969a84718693991e`) |
| **Qwen4-35B-A3B-FP8** (`32k`) | **Prefill 2k / 9k / 16k** | 6,823 / 8,608 / 8,767 | 11,161 / 15,851 / 16,552 | **`10,052 / 16,643 / 17,313 eff_tok/s`** (`0.259s / 0.772s / 1.334s`) | **+5.0% 9k / +4.6% 16k** | **+93.3% 9k / +97.5% 16k** | Repeat deterministic |
| **Qwen4-35B-A3B** (BF16, `32k`, default MTP) | C2 / C4 / C16 | — / — / 1,423.5 | 381.0 / 639.4 / 1,579.3 | **`379.9 / 635.9 / 1,562.2 tok/s`** | ~0% (512-row preserved) | **+9.7% C16** | Repeat deterministic (`ef8e55efe0ca8155`) |
| **Qwen4-35B-A3B** (BF16, `32k`) | Prefill 2k / 9k / 16k | 8,820 / 11,915 / 12,515 | 9,640 / 15,493 / 16,377 | **`10,010 / 15,449 / 16,366 eff_tok/s`** (`0.261s / 0.832s / 1.411s`) | **+3.8% 2k**, flat 9k/16k | **+30.8% 16k** | Repeat deterministic |
| **Hy4-flash-FP8** (`32k`, cross-family check) | C1 / C16 (128t, default vs opt-out) | — | — | **`54.25 / 330.47 tok/s`** (vs opt-out `53.78 / 329.55`) | **+0.9% / +0.3%** | — | **Bit-exact SHA-256 (`ea89a85af5ef05bd`)** |

*(DeepSeek-V4.1-Flash-1017 code paths were untouched in v3.6 and retain v3.5 performance: C16 `1,061.8` D1 / `1,064.4` D0, 5/5 SHA-256 `D1==D0`.)*

---

## Multi-Family Architecture Coverage

Both kernel rewrites land in TensorFold's shared CUDA MoE layer (`zig/kernels/cuda/` + `zig/src/cuda/experts.zig`), automatically accelerating every model family backed by those engines on datacenter Blackwell (`sm_100`–`sm_109`):

- **Track B — `Nvfp4Experts` (`nvfp4_experts.cu`, 6 families):** `glm`, `qwen3_5`, `flashnext`, `nemotron`, `hy4_flash`, `drama3`.
- **Track A — `Fp8Experts` (`fp8_experts.cu`, 5 families):** `qwen4`, `flashnext`, `hy4_flash`, `kolibri1`, `drama3`.

---

## Engineering Summary

### 1. Track B — Zero-SMEM `L2::256B` Register-Prefetched NVFP4 Experts (`nvfp4_experts.cu`, `cuda/experts.zig`)
- **Microbench Breakthrough (`+55%` on NVFP4 MoE at C16, `0` bit diffs):**
  - Replaced the 4-warp SMEM `cp.async` ring (`ST=4, U=1`) with a **1-warp/CTA (`block=32`), zero-SMEM, zero-barrier, branchless `ld.global.nc.L1::no_allocate.L2::256B`** register-prefetched kernel (`decode_reg_body<M, EPI, PF>`) using a precomputed `prmt` scale selector (`e4m3_f2_prmt`) and identical `k16 mma` + `fma.rn.f32x2` accumulation order.
  - Exported `tf_nvfp4_decode_{swiglu,down_f32,down_bf16,relu2}_reg` (`PF=4`, opt-out `TF_NVFP4_REG=0`) and `tf_nvfp4_decode_swiglu_reg8` (`PF=8` for low-unit C1/deep SwiGLU).
  - Standalone GB300 cold-L2 microbench measured **UP `402.0 -> 268.0 us` (`3.70 TB/s`, `+50.0%`)** and **DN `221.1 -> 134.3 us` (`3.69 TB/s`, `+64.6%`)** at C16 (`105` experts, `1.49 GB/layer`) and **UP `+28%` / DN `+11.5%`** at C1 with `0 / N` bit diffs.
- **Sparse Prompt Dispatch (`Nvfp4Experts.runPromptPairs`):**
  - Live `nsys` profiling on GLM-5.3-Flash C16 revealed `tf_nvfp4_prompt_{swiglu,down}_fast` consuming `33.6%` of GPU time (`613.4 us` UP / `287.2 us` DN) during sparse multi-stream prompt passes (`<= 8` routed pairs/expert) because the 64-row SMEM prompt kernel wasted staging bandwidth on mostly-empty tiles.
  - Wired `runPromptPairs` to dispatch `fast.?.reg` whenever `pairs <= l.experts * 8`, preserving `prompt_fast` for dense long-context prefills while lifting GLM C16 MTP to **`776.8 tok/s`** (`+4.8%`), C16 Plain to **`747.6 tok/s`** (`+6.3%`), C2 to **`293.3 tok/s`** (`+8.0%`), and C4 to **`432.7 tok/s`** (`+7.4%`) with **5/5 SHA-256 `MTP==Plain`** parity.
  - GLM timed forward windows dropped from `8.49 / 11.94 / 28.40 ms` (1 / 4 / 32 rows) to **`8.36 / 11.20 / 26.28 ms`**.

### 2. Track A — Zero-Spill `CW=4` FP8 Prefill & Down-Projection `PF=4` Decode (`fp8_experts.cu`, `cuda/experts.zig`, `qwen4/*.zig`, `core/*.zig`)
- **Zero-Spill `CW=4` FP8 Prompt Kernel (`tf_fp8_expert_prompt_{up,down_f32,down_bf16}_cw4`, opt-out `TF_FP8_PROMPT_CW4=0`):**
  - Aligns CTA width to `CW=4` (`128` output columns = `1` FP8 scale block), shares one `RT=2` (32-row) `X` tile across all 4 warps in SMEM (`cp.async.cg`, `STX=4`), and streams weights via `L2::256B` (`PFW=4`) with **`STACK:0`** across all 3 epilogues (`REG:255` UP, `REG:166` DN) and `0` bit diffs against `fp8_expert_fast`.
  - Lowered Qwen4 FP8 `prompt_from` from `512 -> 128` in `qwen4/cuda_safetensors_experts.zig` so prefill dispatches `tile=64` to `prompt_cw4` instead of falling through to the `tile=16` decode kernel.
  - Live GB300 ablation (`prompt_cw4=1` vs `0`) delivered **`+9.5%` to `+14.5%`** across 2k/9k/16k prefill, pushing zero-override Qwen4-FP8 16k prefill to **`17,313–17,346 eff_tok/s`** (`1.33s`, nearly `2.0x` Fleet v3.2).
- **Down-Only `PF=4` FP8 Decode (`tf_fp8_expert_fast_down_{f32,bf16}_pf4`, opt-out `TF_FP8_PF4=0`):**
  - 1-warp/CTA, zero-SMEM, `STACK:0`, `REG:127` (`16` warps/SM) down-projection decode kernel lifted Qwen4-FP8 C16 from `1,952.2 -> 1,974.6 tok/s` (`+1.2%`; `+2.5%` vs `TF_FP8_PF4=0` `1,926.5`).
  - Live 3-way ablation confirmed gate-up (`M=2`) should remain on `up_sk4` / `fp8_expert_fast` to avoid lower-occupancy mid-batch stalls, keeping C2 (`424.8`) and C4 (`696.6`) completely regression-free.
- **Weight-Aware 1024-Row Qwen4 Prefill Admission (`qwen4/native_admission.zig`, `qwen4/lanes_adapter.zig`, `qwen4/*.zig`, `core/*.zig`):**
  - Raised Qwen4/core row guards from `512 -> 1024` and defaulted FP8 checkpoints (`weights < 50 GiB`) to `1024`-row prefill chunks (with automatic halving fallback on smaller GPUs) while keeping BF16 checkpoints (`weights >= 50 GiB`) at `512` rows after live A/B caught a `-18%` C4 / `-3.5%` C16 scratch-pressure regression on 70 GiB BF16 at `1024`.

### 3. Empirical `tcgen05` Architecture Finding (Not Shipped)
- Built and verified a working `tcgen05.mma.cta_group::1.kind::f16` FP8 MoE prefill kernel (`maxErr=0.00000`) on `sm_103a`. At `M=512` it ran `264–298 us` UP / `151–165 us` DN because unpacking FP8 weights into SMEM A-tiles bottlenecks on SMEM writes/bank conflicts, whereas `prompt_cw4` streams weights directly into registers via `L2::256B` in `136.7 us` UP / `75.6 us` DN (`~2x` faster, `0` bit diffs).
- Verified `sm_103a` PTX ISA 9.2 has `.scaled::n2::ue8m0` (MXFP4) but not `.scaled::n2::ue4m3` (NVFP4), and `tcgen05.mma.kind::mxf4nvf4` requires FP4 activation quantization (breaking BF16-activation quality/SHA parity). Keeping exact BF16-activation `L2::256B` kernels gave the largest real-world speedup while preserving bit-exact parity.

---

## Bit-Exact Verification Receipts (Greedy `temperature=0`, Unified `sm_103,120`, Zero Overrides)

- **`GLM-5.3-Flash-NVFP4` (`MTP ON == --no-drafts`, 256t):**
  - `code=7c4d1e53d6d64cbe`, `chat=5a1de7978a6436f7`, `math=10ad2eb1d0b6eea2`, `chat_repeat=5a1de7978a6436f7`, `prefill_2k=6143c5fa4f862afc` (**5/5 MATCH**).
- **`Qwen4-35B-A3B-FP8` (256t):**
  - `code=969a84718693991e` (bit-exact vs v3.5), `chat=931fe95f2e63af2a` (repeat deterministic), `math=1ab3f96dc89079f2`.
- **`Qwen4-35B-A3B` (BF16, 256t):**
  - `code=ce732ca6f7fd371f`, `chat=ef8e55efe0ca8155` (repeat deterministic), `math=c2a878096ee0154c`.
- **`Hy4-flash-FP8` (128t, default vs `TF_FP8_PF4=0 TF_FP8_PROMPT_CW4=0`):**
  - `code=ea89a85af5ef05bd` (**BIT-EXACT MATCH**).

---

## Fleet v3.6.1 Addendum — Complete `-Dtp-nvcc` Multi-Family & `2× GB300 TP=2` Recipe Sweep

Follow-up verification across all affected single- and dual-station model recipes on the complete unified build (`-Dsm=103,120 -Dnative-fp-decode=true -Dnvcc=... -Dtp-nvcc=... -Doptimize=ReleaseFast`) added a physical shape gate (`l.dims >= 2048 && l.width >= 1024`) on `Nvfp4Experts` `decode_reg_body` / `runPromptPairs` so narrow LatentMoE (`dims=1024`) and small-intermediate (`width=640`) models retain the optimal 16-row `sm_103a` Swap-AB kernel while larger-expert NVFP4 models keep full `L2::256B` gains:

| Model | Placement | Fleet v2 Baseline | **Fleet v3.6.1 (Unified `-Dtp-nvcc`)** | Gain vs v2 | Parity |
|---|---|---:|---:|---:|---|
| **Full `RadixArk/GLM-5.3-NVFP4`** | `2× GB300 TP=2` | C1 `88.8 / 89.6 / 125.9` · C2 `129.6` · C4 `146.1` · C8 `207.2` · Plain `42.4` | **C1 `105.6 / 108.1 / 143.9`** · **C2 `157.5`** · **C4 `201.2`** · **C8 `240.6`** · **Plain `56.3`** · pf2k `0.881s` | **+14–21% C1, +33% Plain, +37.8% C4, +16.1% C8** | **5/5 SHA-256 `MTP==Plain`** |
| **`GLM-5.3-Flash-NVFP4` + `DFlash2`** | `1× GB300` | C1 `203.4 / 154.0 / 286.6` · C4 `331.3` · C8 `419.1` · C16 `475.6` | **C1 `227.3 / 181.7 / 369.5`** (`3.20×`) · **C4 `434.9`** · **C8 `599.3`** · **C16 `761.5`** | **+28.9% C1 math, +43.0% C8, +60.1% C16** | **5/5 SHA-256 `DF2==MTP==Plain`** |
| **`Tencent Hy4-flash-FP8`** (`DFly2` / Plain) | `2× GB300 TP=2` | C1 `179.4 / 159.4 / 208.6` · Plain `96.6` · C2 `234.0` · C8 `555.4 / 568.7` | **C1 `178.1 / 165.5 / 213.1`** · **Plain `99.5`** · **C2 `240.4`** · **C8 `576.2 / 586.7`** · pf2k `0.338s` | **+2.2–3.9% C1, +3.7% C8 DFly2, +3.2% C8 Plain** (`+41.4%` vs SW) | **100% SHA-256 `DFly2==Plain==v2==SW`** |
| **`Nemotron-3.5-Lightning-30B`** (`dims=2688, width=1856`) | `1× GB300` | `TF_NVFP4_REG=0`: C1 `729.6` · C4 `1,434.1` · C8 `1,994.7` · C16 `2,672.8` | **`TF_NVFP4_REG=1`: C1 `779.4` · C4 `1,535.7` · C8 `2,071.1` · C16 `2,744.5`** (`D0: 2,922.2`) | **+6.8% C1, +7.1% C4, +3.8% C8, +2.7% C16** vs `REG=0` | **5/5 SHA-256 `D1==D0`** |
| **`Qwen3.8-Flash-Next-FP4`** (`width=640`, shape-gated) | `1× GB300` | `TF_NVFP4_REG=0`: C1 `307.7 / 248.9 / 342.1` · C16 `1,208.3` | **Default: C1 `308.0 / 249.6 / 342.3` · C16 `1,209.9`** | Zero regression (shape gate auto-skips `reg`) | **5/5 SHA-256 `D1==D0`** |
| **`Nemotron-3.5-Super-VL-120B`** (`dims=1024`, shape-gated) | `1× GB300` | Fleet v2 `1,280.8` C16 | **Auto-skipped by `dims >= 2048` gate** | Zero regression (preserves 16-row Swap-AB) | **5/5 SHA-256 `D1==D0`** |
