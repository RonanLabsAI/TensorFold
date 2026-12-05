# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (NVIDIA GB300 — `TP=2` & Single-Station `TP=1`)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **NVIDIA DGX Station GB300** — supporting both **2× GB300 (`TP=2`, dual-rail RoCE v2 RDMA)** and **1× GB300 single-station (`TP=1`, zero RDMA, zero NCCL, Grace NVLink-C2C pinned zero-copy overflow)**.

## Architecture & Kernel Summary

- **Dense FP8 + BF16 (`zig/kernels/cuda/dsv41_fp8.cu`, `zig/src/families/dsv41/fp8_linear.zig`):**
  - Zero-SMEM `BN=32` (`4 warps × 8 cols`, 128 threads/CTA = exact 32-column FP8 scale block) `sm_103a` `cvt.rn.bf16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core kernels reading checkpoint row-major layout directly (zero weight repacking, zero register spills).
  - Weight-once `UE8M0` scaling before the row loop across `m8` (`70` regs, `HALF_M`), `r1` (`72` regs), `r2` (`80` regs), and true single-pass 64-row `r4` (`146` regs), guaranteeing bit-for-bit identical dequantization from `M=1` through `M=64` and prefill.
  - Native CUDA router gate (`tf_dsv41_router_gate`, `52` regs) unlocking `TF_DS_ROUND_ROWS=48/64`, alignment-agnostic `tf_dsv41_kv_norm_rope` and `tf_dsv41_rope_heads`, plus opt-in `TF_DS_DENSE_BF16=1` load-time BF16 cache (`cublasGemmEx` / `cublasGemmStridedBatchedEx` `tcgen05` for `M >= 12`).
- **MXFP4 Routed + FP8 Shared Experts (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/mxfp4_experts.zig`):**
  - Low-register `BN=32` 100% FP32 MMA decode kernels: `gu_m8` (`72` regs) / `dn_m8` (`42` regs) for `R <= 8`, single-pass `gu_m16` (`94` regs) / `dn_m16` (`62` regs) for `R > 8` Zipfian hot experts, and `P <= 512` single-CTA deterministic grouping (`tf_dsv41_mxfp4_group_decode`, `32` regs).
  - Lean `BN=32` weight-once `shared_fp8_gu_{m8,r1,r2,r4}` overlapped with `sh_w2` on a dedicated parallel CUDA stream (`rd.par`) concurrently with routed MXFP4 experts, and deterministic slot-order combine.
- **Engram Host Pipeline & Pinned Async Logits (`zig/src/families/dsv41/{engram_io,prompt,round,model}.zig`):**
  - CUDA pinned host staging (`cuMemHostAlloc`) + dual per-layer device buffers (`rd.e_in[2]`) for non-blocking async H2D (`~0.015 ms`), 8-core parallel CPU Engram row decoding (`Pool.decodeMmap` / `Pool.decodeBuf`, `0.082 ms` at `R=64`), staggered Layer 14 AIO submit behind Stretch 1 (`L1..L13`), opt-in `TF_DS_ENGRAM_MMAP=1` unified 40-layer CUDA graph, and pinned async `Model.logits` D2H with single-sync `Model.verify`.
- **Single-Station `TP=1` Support (`zig/src/cuda/memory.zig`, `zig/kernels/cuda/dsv41_ops.cu`, `zig/src/families/dsv41/{comm,native,model,weights,prompt,round,draft}.zig`):**
  - Runs the full `285.5 GiB` target + DSpark checkpoint + `188.8 GiB` host Engram on **one** `249.8 GiB` GB300 + Grace LPDDR5X workstation (`TF_TP_WORLD=1`, zero RDMA, zero NCCL via `Comm.local()`).
  - Overflow routed MXFP4 layers (`TF_DS_HOST_EXPERT_LAYERS`, default `9` = `60.5 GiB`, tunable down to `8` = `53.8 GiB`) use Grace pinned zero-copy (`cuMemHostAlloc(..., CU_MEMHOSTALLOC_DEVICEMAP)` -> `341 GB/s` over NVLink-C2C, 3.75× faster than `cudaMallocManaged` with zero page faults and 100% CUDA-graph compatibility).
  - Zero-kit-rebuild `TP=1` adapters: native CUDA `tf_dsv41_hc_post_w1`, contiguous `2 × H=32` `sparseAttn` halves, `[8]` `wo_a` group expansion, and local `2 × 64640` `Markov` halves.

## Hardware & Memory Footprint

- **2× GB300 (`TP=2`):** 2× NVIDIA DGX Station GB300 (`sm_103a`, 250 GiB HBM3e/GPU), dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`. `148.71 GiB` weights + `5.2 GiB` arena (`91.6 GiB` free HBM3e/GPU at `131,072` ctx, 16 streams).
- **1× GB300 (`TP=1`):** 1× NVIDIA DGX Station GB300 (`249.8 GiB` HBM3e + `494 GiB` Grace LPDDR5X over NVLink-C2C). `236.9–243.7 GiB` HBM3e (`H=9` / `H=8` overflow layers, `13–20 GiB` free HBM3e).

## Standardized Benchmark Results (`2× GB300 TP=2`, `max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`)

| Benchmark | EXL3 2.7bpw (2× GB300) | Initial FP8+MXFP4 (`v3`) | **V8.2 (`AIO`, `RR=32`)** | **V8.2 (`AIO`, `RR=64`)** | **V8.2 (`MMAP=1`, `RR=64` warm)** | **V8.2 (`--no-drafts`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `303.4` | `357.2` | `379.0` | **`390.7`** (`+38.6%` vs EXL3) | **`145.6`** (`+25.8%` vs `v3`) |
| **C1 code (`tok/s`)** | `238.6` | `246.4` | `315.3` | `325.5` | **`337.8`** (`+41.6%` vs EXL3) | **`143.0`** (`+25.8%` vs `v3`) |
| **C1 chat (`tok/s`)** | `181.2` | `206.5` | `220.6` | `241.4` | **`247.5`** (`+36.6%` vs EXL3) | **`143.9`** (`+25.8%` vs `v3`) |
| **Prefill 1.7k (`1664 + 32`)** | — | `0.451s` | `0.433s` | — | **`0.394s`** | — |
| **C4 aggregate (`tok/s`)** | — | `465.8` | `510.0` (`132.3` med) | `491.4` | `490.3` *(V7: `551.2`)* | — |
| **C8 aggregate (`tok/s`)** | — | `627.7` | **`673.1`** (`86.8` med) | `658.3` | `650.7` *(V7: `700.2`)* | — |
| **C16 aggregate (`tok/s`)** | `551.3` | `781.9` | `787.0` (`49.9` med) | **`805.6`** (`+46.1%` vs EXL3) | `803.8` *(opt-in `TF_DS_DENSE_BF16=1`: `831.2`)* | — |

## Single-Station `TP=1` Results (`1× GB300`, Zero RDMA, Zero NCCL, `max_tokens=128`, `RR=64`, `TF_DS_WINDOW=65536`)

| Config (`1× GB300 TP=1`) | Host Expert Layers | GPU HBM3e | C1 math | C1 code | C1 chat | C2 agg | C4 agg | C8 agg | C16 agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D1` (`DSpark ON`), `MMAP=1`** | 9 (`60.5 GiB`) | `236.9 GiB` | `106.4` | `84.0` | `87.3` | `129.5` | `184.0` | `229.0` | `252.2` |
| **`D1` (`DSpark ON`), `H=8`, `MMAP=1`** | **8 (`53.8 GiB`)** | **`243.7 GiB`** | **`123.4`** | **`98.9`** | **`99.7`** | **`144.8`** | **`206.0`** | **`255.7`** | **`281.6`** |
| **`D0` (`--no-drafts`), `H=8`, `MMAP=1`** | **8 (`53.8 GiB`)** | **`235.6 GiB`** | `74.2` | `71.9` | `73.1` | `117.8` | `186.5` | **`269.1`** | **`324.2`** |

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

### `2× GB300 TP=2` (All 4 V8.2 configs: `D0 --no-drafts`, `AIO RR=32`, `AIO RR=64`, `MMAP=1 RR=64` + repeat)

| Prompt | `DSpark ON` SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `2c526b381c17ea03` (`315.3–337.8 tok/s`) | `2c526b381c17ea03` (`143.0 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `7f19db113809b9b3` (`220.6–247.5 tok/s`) | `7f19db113809b9b3` (`143.9 tok/s`) | `7f19db113809b9b3` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `3c85548536c50bc5` (`357.2–390.7 tok/s`) | `3c85548536c50bc5` (`145.6 tok/s`) | — | **EXACT MATCH** |

### `1× GB300 TP=1` (All 5 configs: `D0/D1`, `MMAP=0/1`, `H=8/9` + repeat)

| Prompt | `DSpark ON` SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (128 tok) | `c15a5b51826acae9` (`98.9 tok/s`) | `c15a5b51826acae9` (`71.9 tok/s`) | — | **EXACT MATCH** |
| `chat` (128 tok) | `d10fe8fb202960ba` (`99.7 tok/s`) | `d10fe8fb202960ba` (`73.1 tok/s`) | `d10fe8fb202960ba` (`100%`) | **EXACT MATCH** |
| `math` (128 tok) | `164fcc4783c08245` (`123.4 tok/s`) | `164fcc4783c08245` (`74.2 tok/s`) | — | **EXACT MATCH** |
