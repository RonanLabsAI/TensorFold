# GB300 `sm_103a` Fleet Turbo Receipt (Shared Kernels + GLM-5.3 + Nemotron-3.5)

Bit-exact `sm_103a` kernel, scheduling, and CUDA Graph optimizations ported from the DeepSeek-V4.1-Flash GB300 track across TensorFold's shared CUDA math stack and flagship native CUDA model families (`GLM-5.3-Flash-NVFP4`, `Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, and `Nemotron-3.5-Lightning-30B-A3B-NVFP4`) on **1× NVIDIA DGX Station GB300** (`sm_103a`, 250 GiB HBM3e, `CUDA 13.2`, `Zig 0.17.0`).

## Architecture & Kernel Summary

- **Shared `sm_103a` Hardware FP4/FP8 Decode & Grouped MoE (`zig/kernels/cuda/{nvfp4_experts,fp8_experts,qmmf,prompt16}.cu`, `zig/src/cuda/{experts,qmmf,nvfp4,qlinear}.zig`, `zig/build/cuda.zig`, `zig/src/core/draft_depth.zig`):**
  - Enabled arch-specific `.sm103a = true` compilation for `nvfp4_experts`, `fp8_experts`, `qmmf`, and `prompt16` so Blackwell `sm_103a` executes hardware `cvt.rn.bf16x2.e2m1x2` / `cvt.rn.bf16x2.e4m3x2` + `f32x2` FMA with Swap-AB + `cp.async` staging rings (`TF_SM103_EXPERTS=0`, `TF_SM103_QMMF=0` opt-outs).
  - Added bit-exact ordered warp split-K for small NVFP4 expert calls (`TF_NVFP4_SPLIT=0`) and 4-group-per-stage `qmmf_fast_g` (`TF_QMMF_G=0`).
  - Raised `core.draft_depth.max_rows` from `16 → 64` and chunked `Affine4Kernels.decode` in bit-exact 16-row strips so wide decode rounds (`>16` rows) work on `.affine4` MTP/MLX layers without `WindowTooWide`.
- **GLM-5.3 (`zig/src/families/glm/{cuda_graphs,cuda_engine,cuda_lanes,cuda_forward,cuda_mtp,cuda_weights,cuda_kda}.zig`, `zig/kernels/cuda/glm_*.cu`):**
  - Fixed `--no-drafts` (`D0`) zero-batching, unlocked 16-stream shared verification and batched MTP, overlapped shared and routed experts, and parallelized weight packing across 8 Grace CPU workers (cold load **`113s → 54s`** in `D1`, **`109s → 51s`** in `D0`).
  - Captured full decode rounds in CUDA Graphs (`cuda_graphs.zig`, `385` `cuGraphLaunch` calls, `TF_GLM_GRAPHS=0`), plus faster BF16 projections (`TF_GLM_FAST_B16=0`) and KDA (`TF_GLM_FAST_KDA=0`).
- **Nemotron-3.5 (`zig/src/families/nemotron/{cuda_engine,cuda_lanes,cuda_forward,cuda_glue,cuda_mtp,cuda_latent,cuda_state,cuda_kernels}.zig`, `zig/kernels/cuda/nemotron_{attention,mamba,latent,ops}.cu`):**
  - Fixed `--no-drafts` (`D0`) zero-batching (`TF_NEMO_GB300_BATCH=0`), raised `max_streams` and `MAXSEG` (`8 → 16`, cutting Mamba and Attention launches in half at C16 and fixing `attentionSegs` relative `row0` offsets for arbitrary chunking), unlocked 32-row shared decode (`TF_NEMO_WIDE_ROWS=0`), generalized `tf_plan_routed` for 512 experts/top-22, and overlapped shared experts on the side stream for both latent and classic MoE (`TF_NEMO_PAR_SHARED=0`, fixing classic `sh_items` for `rows > 16`).
  - Batched zero-draft MTP absorbs (`Head.absorbs`, `16 → 1`), added a repeat-gated 8-slot LRU CUDA Graph cache for shared rounds (`TF_NEMO_SHARED_GRAPH=0`), and added `float4` vectorized latent combine/out kernels (`TF_NEMO_FUSE=0`).

## Standardized Benchmark Results (`1× GB300`, `max_tokens=256`, `temperature=0`, `ctx=32768`, zero overrides, warm)

### 1. `nvidia/GLM-5.3-Flash-NVFP4` (`TF_GLM_RANK=0 TF_GLM_WORLD=1`)

| Workload | `D1` Baseline | **`D1` Fleet Turbo** | `D1` Gain | `D0` Baseline | **`D0` Fleet Turbo** | `D0` Gain |
|---|---:|---:|---:|---:|---:|---:|
| **Cold Load (`s`)** | `113s` | **`54s`** | **`2.09×` faster** | `109s` | **`51s`** | **`2.14×` faster** |
| **C1 code (`tok/s`)** | `115.0` | **`164.5`** | **`+43.0%`** | `67.8` | **`102.0`** | **`+50.4%`** |
| **C1 chat (`tok/s`)** | `117.5` | **`168.9`** | **`+43.7%`** | `67.8` | **`102.3`** | **`+50.9%`** |
| **C1 math (`tok/s`)** | `156.8` | **`225.3`** | **`+43.7%`** | `67.8` | **`102.5`** | **`+51.2%`** |
| **C2 agg (`tok/s`)** | `162.4` | **`244.7`** | **`+50.7%`** | `67.7` | **`166.1`** | **`2.45×`** |
| **C4 agg (`tok/s`)** | `223.3` | **`354.5`** | **`+58.8%`** | `67.7` | **`245.9`** | **`3.63×`** |
| **C8 agg (`tok/s`)** | `285.5` | **`464.9`** | **`+62.8%`** | `67.7` | **`349.1`** | **`5.16×`** |
| **C16 agg (`tok/s`)** | `283.8` | **`553.4`** | **`1.95×` (`+95.0%`)** | `67.7` | **`444.5`** | **`6.57×`** |

### 2. `nvidia/Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (Latent 512-Expert MoE)

| Workload | `D1` Baseline | **`D1` Fleet Turbo** | `D1` Gain | `D0` Baseline | **`D0` Fleet Turbo** | `D0` Gain |
|---|---:|---:|---:|---:|---:|---:|
| **C1 code (`tok/s`)** | `197.1` | **`346.7`** | **`+75.9%`** | `68.9` | **`134.7`** | **`+95.5%`** |
| **C1 chat (`tok/s`)** | `177.0` | **`322.0`** | **`+81.9%`** | `68.9` | **`135.1`** | **`+96.1%`** |
| **C1 math (`tok/s`)** | `293.8` | **`498.9`** | **`+69.8%`** | `68.9` | **`135.0`** | **`+95.9%`** |
| **C2 agg (`tok/s`)** | `225.7` | **`396.8`** | **`+75.8%`** | `68.8` | **`246.9`** | **`3.59×`** |
| **C4 agg (`tok/s`)** | `374.5` | **`612.5`** | **`+63.6%`** | `68.8` | **`427.5`** | **`6.21×`** |
| **C8 agg (`tok/s`)** | `490.7` | **`783.0`** | **`+59.6%`** | `68.8` | **`690.2`** | **`10.03×`** |
| **C16 agg (`tok/s`)** | `490.5` | **`936.3`** | **`+90.9%` (`1.91×`)** | `68.8` | **`1,063.8`** | **`15.46×`** |

### 3. `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` (Classic 128-Expert MoE + Affine4 MTP)

| Workload | `D1` Baseline | **`D1` Fleet Turbo** | `D1` Gain | `D0` Baseline | **`D0` Fleet Turbo** | `D0` Gain |
|---|---:|---:|---:|---:|---:|---:|
| **C1 code (`tok/s`)** | `613.4` | **`782.6`** | **`+27.6%`** | `248.7` | **`391.9`** | **`+57.6%`** |
| **C1 chat (`tok/s`)** | `593.9` | **`780.6`** | **`+31.4%`** | `249.5` | **`394.3`** | **`+58.0%`** |
| **C1 math (`tok/s`)** | `747.3` | **`968.8`** | **`+29.6%`** | `249.8` | **`394.9`** | **`+58.1%`** |
| **C2 agg (`tok/s`)** | — | **`987.5`** | — | `249.0` | **`715.7`** | **`2.87×`** |
| **C4 agg (`tok/s`)** | `1,130.7` | **`1,470.0`** | **`+30.0%`** | `249.2` | **`1,223.6`** | **`4.91×`** |
| **C8 agg (`tok/s`)** | `1,446.9` | **`1,905.3`** | **`+31.7%`** | `249.3` | **`1,891.2`** | **`7.59×`** |
| **C16 agg (`tok/s`)** | `1,573.4` | **`2,292.8`** | **`+45.7%`** | `249.1` | **`2,792.3`** | **`11.21×`** |

## Bit-Exact Determinism & Speculative Parity Gate (100% PASS)

All three models match **baseline `== D0 == D1 == repeat`** bit-for-bit across every stream (`C1`–`C16`), and `tf-cuda-test glue` passed **`1293/1293`** byte-equal GPU-vs-reference comparisons on GB300 (`0` `compute-sanitizer` `memcheck`/`racecheck`/`synccheck` errors):

| Model | `code` SHA-256 | `chat` SHA-256 | `math` SHA-256 | Multi-Stream (`C2`/`C4`/`C8`/`C16`) `D0 == D1` |
|---|---|---|---|---|
| **GLM-5.3-Flash-NVFP4** | `1d78bec1c6f9136a` | `a5082362b1eb5a6b` | `b190ebef87121af7` | **EXACT (`136/136` sweep hashes)** |
| **Nemotron-3.5-Super-VL-120B-NVFP4** | `68df83b814f00f33` | `5b896a8d34092050` | `ad8efb1e75e13380` | **EXACT (`2/2`, `4/4`, `8/8`, `16/16`, `4,096/4,096` tok)** |
| **Nemotron-3.5-Lightning-30B-NVFP4** | `8d11988a8e7b82a3` | `04b010fdbc2c313d` | `e3522a634b9c5a99` | **EXACT (`2/2`, `4/4`, `8/8`, `16/16`, `4,096/4,096` tok)** |
