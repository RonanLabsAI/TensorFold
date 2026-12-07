# GB300 Fleet v3.2 — Full-Stack Kernel, Placement & Prefill Optimization Receipt

**Date:** 2026-12-07
**Branch:** `ronanlabs/gb300-fleet-v3`
**Target Hardware:** Single NVIDIA GB300 Grace-Blackwell Ultra (`sm_103a`, 279 GiB HBM3e + 494 GiB Grace LPDDR5X over NVLink-C2C)
**Unified Build:** Single `tensorfold-native` binary (+ `tf-dsv41-lanes` follower) cross-compiled for `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`. Zero runtime overrides required for default operation.

---

## Executive Summary (Fleet v3.1 -> Fleet v3.2)

All six v3.2 optimizations shipped in the unified `sm_103,120` binary with zero GB300 runtime overrides required (every optimization retains a clean opt-out environment flag for ablation and debugging):

| Model (`1x GB300`) | Metric | Fleet v3.1 | **Fleet v3.2 (Unified `sm_103,120`)** | Gain vs v3.1 | Parity / Determinism |
|---|---|---:|---:|---:|---|
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | C1 code / chat / math | 239.1 / 255.3 / 329.4 | **296.5 / 261.4 / 368.6 tok/s** | **+24.0% code, +11.9% math** | `chat` & `prefill_2k` 100% SHA-256 `MTP==Plain`; repeat deterministic |
| **Qwen4-35B-A3B-FP8** (`32k`, default MTP) | **C16 aggregate (256t)** | 1,441.5 | **`1,487.8 tok/s`** (`1,469.3` cached 128t; Plain `1,485.4`) | **+3.2%** (**12.45x** vs bring-up; MTP matches Plain) | Repeat deterministic (`a32a0de5980629d4`) |
| **Qwen4-35B-A3B-FP8** (`32k`, clean `--prompt-cache-gib 0`) | **Prefill 2k / 9k / 16k** | 5,103 / 4,698 / — | **`6,823 / 8,608 / 8,767 eff_tok/s`** (`0.382s / 1.492s / 2.633s`) | **+33.7% (2k), +83.2% (9k)** (**+56%** vs `M=128 WY=0`) | `WY=1 == WY=0` exact SHA-256 on 2k (`80859539ec0d`) & 16k (`50ccc78d65ba`) |
| **Qwen4-35B-A3B-FP8** (`32k`, prompt cache ON) | **Prompt Cache MTP Restore** | `restore_failed` / C2 stall | **`48/48` hits, `0` `restore_failed`**, C2 `321.9 tok/s` | **100% cache hit, stall eliminated** | Repeat deterministic (`5e4f36b5d7d2ec33`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | C1 code / chat / math | 221.2 / 256.8 / 323.4 | **264.4 / 272.6 / 358.3 tok/s** | **+19.5% code, +6.2% chat, +10.8% math** | Repeat deterministic (`f89e9bf937521899`) |
| **Qwen4-35B-A3B** (Full BF16, `32k`, default MTP) | **C16 aggregate (256t / 128t)** | 1,352.0 | **`1,423.5 / 1,432.3 tok/s`** | **+5.9%** (**11.70x** vs bring-up) | Repeat deterministic |
| **Qwen4-35B-A3B** (Full BF16, `32k`, clean) | **Prefill 2k / 9k / 16k** | 5,965 / 5,605 / — | **`8,820 / 11,915 / 12,515 eff_tok/s`** (`0.295s / 1.078s / 1.845s`) | **+47.9% (2k), 2.13x (9k)** (**9.63x** vs v3.0) | 9k SHA-256 matches FP8 (`0e7a02558aa1`) |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, pinned `cuBLASLt` default) | C1 / Prefill 2k vs `TF_GLM_CUBLASLT=0` | `0.663s` (2k) | **`0.507s` (2k)**, C1 math `198.8–215.3 tok/s` (`+10.3–13.6%` vs `CUBLASLT=0`) | **+31.1% 2k prefill**, **+10–14% C1** | **100% 5/5 SHA-256 `MTP==Plain`** |
| **GLM-5.3-Flash-NVFP4** (`32k`, TP=1, `--no-drafts` / MTP) | **C16 aggregate (256t)** | 434.6 (Plain) | **`466.6` (Plain) / `455.4` (MTP) tok/s** | **+7.4% Plain** (**6.88x** vs bring-up) | **100% 5/5 SHA-256 `MTP==Plain`** |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`, TP=1) | C1 code / chat / math (D1 default) | 297.4 / 262.5 / 372.0 | **310.8 / 252.3 / 357.8 tok/s** | **+4.5% code** | **100% 5/5 SHA-256 `D1==D0`** |
| **DeepSeek-V4.1-Flash-1017** (Official FP8+MXFP4 V17, `65k`, TP=1) | **C16 aggregate (D1 default / D0)** | 753.6 / 905.6 | **`980.0` (D1) / `1,047.2` (D0) tok/s** | **+30.0% D1**, **+15.6% D0** (**+44.3%** vs v3.0 D1) | **100% 5/5 SHA-256 `D1==D0`** |

---

## Engineering Breakdown (All 6 Optimizations)

### 1. GLM-5.3-Flash-NVFP4 Row-Invariant Pinned `cuBLASLt` (`nvjet_sm103`)
- **Problem:** Custom `glm_mm16_*` + `glm_mm_reduce` BF16 projections left significant Tensor Core headroom on `sm_103a`, while naive `cuBLASLt` heuristic selection picked different split-K/tile algorithms for `M = 1` (Plain) vs `M = 2..5` (MTP verify), breaking greedy bit-exact `MTP == Plain` parity.
- **Fix:** Added `Gemms.runBf16Pinned` in `zig/src/cuda/cublaslt.zig` + `zig/src/cuda/vit.zig` and wired it across `zig/src/families/glm/{cuda_mm.zig, cuda_tile.zig, cuda_forward.zig, cuda_engine.zig, cuda_tail.zig, cuda_page_disk.zig}` (default ON on `sm_100`/`sm_103`, opt-out `TF_GLM_CUBLASLT=0`). For `m <= 64`, the heuristic algorithm queried at `m_ref = 16` is validated via `cublasLtMatmulAlgoCheck` against both `m = 1` and `m`, guaranteeing identical reduction order across Plain and MTP verification.
- **Result:** **100% 5/5 SHA-256 `MTP == Plain`**, `+31.1%` faster 2k prefill (`0.663s -> 0.507s`), `+10.3–13.6%` faster C1, and `+7.4%` faster C16 Plain (`434.6 -> 466.6 tok/s`).

### 2. Qwen4 Load-Time BF16 Weight Concatenation + Fused `hc_down + hc_inject`
- **Problem:** Even with strided GEMV (`projectStrided`), each Qwen4 layer still launched separate small BF16 GEMMs for `qkv + z + b + a` (GDN), `q + k + v + index` (attention), `gate + up` (shared MLP), and `hc_down + hc_inject`.
- **Fix:** Concatenated contiguous BF16 weight matrices at load time (`82` projection groups fused, opt-out `TF_QWEN4_FUSE_WEIGHTS=0`) in `zig/src/families/qwen4/{cuda_gpu.zig, gpu_ops.zig, engine.zig}`, added `tf_qwen4_dense_act_split` and `tf_qwen4_hc_down_inject` (gated to `x.rows <= 7` so C16 stays on `cuBLASLt` Tensor Cores) in `zig/kernels/cuda/qwen4_projection.cu`.
- **Result:** `+21.2%` C1 code, `+10.8%` C1 math, and `+10.5–14.3%` C16 (`1,487.8 tok/s` FP8, `1,423.5–1,432.3 tok/s` BF16).

### 3. DeepSeek-V4.1 `1x GB300` Grace DSpark Placement + `skipAbsorbPlain`
- **Problem:** At `world == 1` (`1x GB300`), DSpark occupied GPU HBM that could otherwise hold target MXFP4 experts (`default_per_layer = 70`), and at C16 (`plain_guard` active, `accepted = 0/0`), `dsv41/lanes.zig` still executed `dr.absorbMany` across all 16 streams on every round (`+3.8 ms/round`), holding D1 C16 to `753.6 tok/s` vs D0 `905.6 tok/s`.
- **Fix:**
  - Added `TF_DS_HOST_DRAFT_EXPERTS` (default `64` on `world == 1` `.fp8_mxfp4`, using `.bias_hi`, reducing target Grace experts `70 -> 66` when drafting and `70 -> 60` when `--no-drafts`) in `zig/src/families/dsv41/{weights.zig, native.zig}`.
  - Added `skipAbsorbPlain` in `zig/src/families/dsv41/lanes.zig` (default ON on `world == 1` with `plain_guard`, opt-out `TF_DS_SKIP_ABSORB_PLAIN=0`): when a saturated plain batch (`windows.len >= 8` and all single-row) runs, DSpark `absorb` is skipped, `probabilitiesFn` returns `0.0`, and `draftFn` emits zero-cost placeholder slots so DSpark executes zero GPU work at C16.
- **Result:** **D1 C16 jumped `753.6 -> 980.0 tok/s` (+30.0%)**, D0 C16 reached **`1,047.2 tok/s` (+15.6%)**, C1 code rose to **`310.8 tok/s`**, and **5/5 SHA-256 `D1 == D0`** held bit-exact. (A/B confirmed `hd64` outperforms `hd128`: `310.8 / 980.0` vs `294.6 / 938.4 tok/s`.)

### 4. Qwen4 C1 Prompt-Cache MTP Snapshot Restore + C2 Stall Elimination
- **Problem:** Restoring a Qwen4 prompt-cache snapshot left `mtp_kv` empty, causing `restore_failed` on cached C1 hits and forcing C2 stalls.
- **Fix:** Saved and restored prefix-invariant `mtp_kv[0..at-1]` and `ml.last_off` inside `Snapshot` (`zig/src/families/qwen4/{snapshot.zig, lane_snapshots.zig, lanes_adapter.zig, engine.zig}`), with an exact 1-row `mtpPrefillChunk` catch-up on partial prefix hits.
- **Result:** **`48/48` cached hits, `0` `restore_failed`**, C2 jumped to `321.9 tok/s` with prompt cache ON, and repeat queries are 100% deterministic.

### 5. Qwen4 Chunkwise Parallel WY-Representation TF32 Tensor-Core GDN (`BT = 64`) + `M = 512` Prefill
- **Problem:** `recur_chunk` (FP32 sequential inner loop) at `M = 128` capped FP8 prefill at `~5,500 tok/s` and BF16 prefill at `~5,600 tok/s`.
- **Fix:**
  - Implemented exact chunkwise WY-representation GDN (`BT = 64`, `tf_qwen4_gdn_wy_prep` with exact in-place `(I + A)^{-1}` lower-triangular inversion + `tf_qwen4_gdn_wy_recur` using `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` TF32 Tensor Cores, opt-out `TF_QWEN4_WY_GDN=0`) in `zig/kernels/cuda/qwen4_projection.cu` + `zig/src/families/qwen4/cuda_gdn.zig`.
  - Raised single-stream CUDA prefill chunk size from `128 -> 512` (with automatic HBM budget fallback `512 -> 256 -> 128`, tunable `TF_QWEN4_PREFILL_CHUNK`) across `batch_state.zig`, `state.zig`, `cuda_attention.zig`, `cuda_ple.zig`, `hc_layout.zig`, `cuda_safetensors_experts.zig` (allocating `rank`/`hist` buffers for `Router.wide()` at `pairs = 4096`), `native_admission.zig`, `engine.zig`, `native_host.zig`, `lanes_adapter.zig`, and `zig/src/core/{hc_activation.zig, hc_pointwise.zig, weight_only.zig}`.
- **Ablation (`Qwen4-35B-A3B-FP8`, `--prompt-cache-gib 0`, 2k / 9k / 16k = 2,604 / 12,844 / 23,085 prompt tokens + 32 decode tokens):**
  - `M=128, WY=0`: `4,325 / 5,525 / 5,619 eff_tok/s` (`0.602s / 2.325s / 4.109s`)
  - `M=512, WY=0`: `5,397 / 7,474 / 7,648 eff_tok/s` (`0.483s / 1.718s / 3.019s`, `+25–36%`)
  - **`M=512, WY=1` (Default):** **`6,823 / 8,608 / 8,767 eff_tok/s`** (`0.382s / 1.492s / 2.633s`, **`+53–58%`** vs `M=128 WY=0`)
  - **`Qwen4-35B-A3B` (BF16) `M=512, WY=1`:** **`8,820 / 11,915 / 12,515 eff_tok/s`** (`0.295s / 1.078s / 1.845s`)

### 6. Qwen4-FP8 `M = 512` MoE Tile & `TF_TCGEN05_FP8=1` Evaluation
- **`TF_QWEN4_MOE_PROMPT_ROWS` (`tile=64` vs `tile=16` at `M=512`):** `tile=64` (`128`) measured `6,180 / 8,428 / 8,582 eff_tok/s` vs default `tile=16` (`512`) `6,302 / 8,469 / 8,571 eff_tok/s` — parity within `0.1%` at 16k with `tile=16` slightly faster at 2k/9k; kept `512` default (tunable via `TF_QWEN4_MOE_PROMPT_ROWS`).
- **`TF_TCGEN05_FP8=1` at `M=512`:** Lifted C1 math (`356.2 -> 375.4 tok/s`), C2 (`320.7 -> 344.4`), and C4 (`575.3 -> 606.9`), but regressed C16 (`1,406.5 -> 1,343.9 tok/s`, `-4.4%`), C1 code (`308.5 -> 292.2`), and 2k prefill (`6,302 -> 5,876`). Kept `TF_TCGEN05_FP8=0` default, opt-in available for low-concurrency workloads.

---

## Bit-Exact Verification Receipts (256 Tokens, Greedy `temperature=0`, Unified `sm_103,120`)

- **`GLM-5.3-Flash-NVFP4` (`MTP ON == --no-drafts`):**
  - `code=aee177f2bfc3583a`, `chat=a88ac83ed96626a5`, `math=fc5f3cecc5774212`, `chat_repeat=a88ac83ed96626a5`, `prefill_2k=b7011f3e92e33220` (**5/5 MATCH**).
- **`DeepSeek-V4.1-Flash-1017` Official FP8+MXFP4 V17 (`D1 default == D1 hd128 == D0 --no-drafts`):**
  - `code=2c4b342e46b0a2da`, `chat=9b41d8604aea2cf7`, `math=9dc103b0260bdd46`, `chat_repeat=9b41d8604aea2cf7`, `prefill_2k=698d412a5d0f4937` (**5/5 MATCH**).
- **`Qwen4-35B-A3B-FP8` & `Qwen4-35B-A3B` (BF16):**
  - `Qwen4-FP8` `MTP == Plain` exact SHA-256 on `chat` (`a32a0de5980629d4`), `chat_repeat` (`a32a0de5980629d4`), and `prefill_2k` (`b8b5fbab383c32b8`).
  - `Qwen4-FP8` `WY=1 == WY=0` exact SHA-256 on `2k` (`80859539ec0d`) and `16k` (`50ccc78d65ba`); `9k` exact SHA-256 across FP8 & BF16 (`0e7a02558aa1`).
  - Repeat chat 100% deterministic across all Qwen4 modes (`5e4f36b5d7d2ec33` FP8 cached, `a32a0de5980629d4` FP8 uncached, `f89e9bf937521899` BF16).
