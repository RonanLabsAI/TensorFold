# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (NVIDIA GB300 — `TP=2` & Single-Station `TP=1`)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **NVIDIA DGX Station GB300** — supporting both **2× GB300 (`TP=2`, dual-rail RoCE v2 RDMA)** and **1× GB300 single-station (`TP=1`, zero RDMA, zero NCCL, Grace NVLink-C2C pinned zero-copy per-expert cold split)**.

## Architecture & Kernel Summary

- **Deterministic `cublasLt` `tcgen05` BF16 + Dense FP8 (`zig/src/families/dsv41/{cublas,fp8_linear,prompt,round}.zig`, `zig/kernels/cuda/dsv41_fp8.cu`):**
  - Load-time FP8 -> BF16 dense/shared/Engram/DSpark + router weight cache (`TF_DS_DENSE_BF16`, auto-enabled when free HBM >= 32 GiB) dispatched through a cached **`libcublasLt.so.13`** plan cache (`SPLITK_NUM=1, REDUCTION_SCHEME=NONE` for wide-N & strided-batched `wo_a`; fixed `SPLITK_NUM=4, REDUCTION_SCHEME=COMPUTE_TYPE` for narrow-N/wide-K decode shapes — zero stream-K, zero atomics, 100% bit-exact).
  - Zero-SMEM `BN=32` (`4 warps × 8 cols`, 128 threads/CTA = exact 32-column FP8 scale block) `sm_103a` `cvt.rn.bf16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core kernels for `M < 12` (`m8`, `r1`, `r2`, `r4`), keeping `R <= 8` on 3.5 us `rowmmGate` and switching `R > 8` router gate to `~6 us` flat `cublasLt(sk=4)`.
  - `round.max_rows = 128` (`TF_DS_ROUND_ROWS=96/128`), `draft.max_absorb = 128`, `P <= 1024` single-CTA deterministic grouping, and 33 MiB RDMA ring so C16 runs full `depth=5` speculative verification without chunking.
- **Half-Bandwidth BF16 RDMA Decode All-Gather (`zig/kernels/cuda/dsv41_ops.cu`, `zig/src/families/dsv41/{ops,round,model}.zig`):**
  - Vectorized 8-element PDL-overlapped `tf_ds_f32_to_bf16_vec8` / `tf_ds_bf16_to_f32_vec8` (`TF_RDMA_BF16=1`, default ON for `fp8_mxfp4` RDMA, opt-out via `TF_RDMA_BF16=0`), halving all 80 decode RDMA partial all-gathers per round while keeping FP32 `head_gather` lossless.
- **MXFP4 Routed + FP8 Shared Experts (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/mxfp4_experts.zig`):**
  - Low-register `BN=32` 100% FP32 MMA decode kernels: `gu_m8` (`72` regs) / `dn_m8` (`42` regs) for `R <= 8`, single-pass `gu_m16` (`94` regs) / `dn_m16` (`62` regs) for `R > 8` Zipfian hot experts, and `P <= 1024` deterministic grouping (`tf_dsv41_mxfp4_group_decode`, `tf_dsv41_mxfp4_group_decode_split`).
  - Shared expert (`sh_w1`/`sh_w3`/`swiglu_bf16`/`sh_w2`, all with proper Blackwell `griddepcontrol.wait` / `launch_dependents` PDL sync) overlapped on a dedicated parallel CUDA stream (`rd.par`, `4 MiB` `cublasLt` workspace) concurrently with routed MXFP4 experts, followed by deterministic slot-order combine.
- **Single-Station `1× GB300 TP=1` Turbo (`zig/src/families/dsv41/{weights,mxfp4_experts,native}.zig`, `zig/kernels/cuda/dsv41_mxfp4_experts.cu`):**
  - Runs the full `285.5 GiB` target + DSpark checkpoint + `188.8 GiB` host Engram on **one** `249.8 GiB` GB300 + Grace LPDDR5X workstation (`TF_TP_WORLD=1`, zero RDMA, zero NCCL via `Comm.local()`).
  - **512B-coalesced warp SMEM staging over NVLink-C2C** (`gu_{m8,m16,r2}_split`, `dn_{m8,m16,r2}_split`) lifting Grace NVLink-C2C expert bandwidth from `167 GB/s` -> **`384.8 GB/s` (97% of 398 GB/s hardware ceiling)**, plus **host-first CTA ordering** (`group_decode_split`, `group_prefix_split`) overlapping HBM3e experts behind Grace NVLink-C2C fetches at ~100% efficiency.
  - **Per-expert cold splitting (`HostExpertPolicy.bias_hi`, default):** places `70/384` highest-`gate.bias` cold experts per layer + `embed.weight` in Grace pinned zero-copy (`50.3 GiB` Grace, `235.2 GiB` HBM weights, `240.8 GiB` total HBM with DSpark ON; `60/384` = `43.3 GiB` Grace with `--no-drafts`), replacing coarse whole-layer overflow.
- **Engram Host Pipeline & Pinned Async Logits (`zig/src/families/dsv41/{engram_io,prompt,round,model}.zig`):**
  - CUDA pinned host staging (`cuMemHostAlloc`) + dual per-layer device buffers (`rd.e_in[2]`), 8-core parallel CPU Engram row decoding (`Pool.decodeMmap` / `Pool.decodeBuf`), staggered Layer 14 AIO submit, opt-in `TF_DS_ENGRAM_MMAP=1` unified 40-layer CUDA graph, and pinned async `Model.logits` D2H with single-sync `Model.verify`.

## Hardware & Memory Footprint

- **2× GB300 (`TP=2`):** 2× NVIDIA DGX Station GB300 (`sm_103a`, 250 GiB HBM3e/GPU), dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`. `157.0 GiB` total HBM/GPU (including `7.52 GiB` BF16 dense/shared/router cache, `83.3 GiB` free HBM3e/GPU at `131,072` ctx, 16 streams).
- **1× GB300 (`TP=1`):** 1× NVIDIA DGX Station GB300 (`249.8 GiB` HBM3e + `494 GiB` Grace LPDDR5X over NVLink-C2C). `240.8 GiB` HBM3e (`70/384` Grace cold experts/layer + host `embed.weight`, `65,536` ctx, 16 streams, DSpark ON) / `240.0 GiB` HBM3e (`60/384` Grace, `--no-drafts`).

## Standardized Benchmark Results — `2× GB300 TP=2` (`max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`, `TF_DS_ENGRAM_MMAP=1`, warm)

| Benchmark | EXL3 2.7bpw (`2× GB300`) | V8.2 (`MMAP=1`, `RR=64`) | **V9.1 `F32 RDMA` (`RR=96`, `D1`)** | **V9.1 `BF16 RDMA` (`RR=96`, `D1`)** | **V9.1 `BF16 RDMA` (`RR=128`, `D1`)** | **V9.1 `F32` / `BF16` (`--no-drafts`, `D0`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `390.7` | **`389.6`** | `387.5` | `387.4` | **`149.6`** / `145.3` |
| **C1 code (`tok/s`)** | `238.6` | `337.8` | `301.1` | **`336.0`** | **`336.0`** | **`149.0`** / `146.9` |
| **C1 chat (`tok/s`)** | `181.2` | `247.5` | **`268.5`** | `265.6` | `265.6` | **`149.4`** / `147.3` |
| **Prefill 1.7k (`1664 + 32`)** | — | `0.394s` | `0.367s` | `0.354s` | **`0.352s`** | — |
| **C2 aggregate (`tok/s`)** | — | — | **`381.9`** (`196.4` med) | `379.7` (`193.4` med) | `380.4` (`192.5` med) | — |
| **C4 aggregate (`tok/s`)** | — | `510.0` | `528.0` (`138.6` med) | `555.4` (`141.3` med) | **`559.6`** (`140.0` med) | `465.2` / `461.0` |
| **C8 aggregate (`tok/s`)** | — | `673.1` | `816.2` (`104.9` med) | `827.4` (`108.6` med) | **`846.9`** (`110.6` med) | — |
| **C16 aggregate (`tok/s`)** | `551.3` | `805.6` | **`1,102.8`** (`70.7` med) | **`1,142.3`** (`74.3` med, **`+41.8%` vs V8.2**, **`+107.2%` vs EXL3**) | **`1,137.7`** (`74.2` med) | `926.9` / **`956.8`** |

## Single-Station `1× GB300 TP=1` Results (Unified V9.1 Binary, Zero RDMA, Zero NCCL, `max_tokens=256`, `RR=64`, `ctx=65536`)

| Config (`1× GB300 TP=1`) | Grace Split Policy | GPU HBM3e | C1 math | C1 code | C1 chat | C2 agg | C4 agg | C8 agg | C16 agg | Prefill 1.7k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial `TP=1` (`H=8` whole-layer, 128 tok) | 8 whole layers (`53.8 GiB`) | `243.7 GiB` | `123.4` | `98.9` | `99.7` | `144.8` | `206.0` | `255.7` | `281.6` | — |
| **V9.1 `D1` (`DSpark ON`, unified binary)** | **`70/384` `bias_hi` (`50.3 GiB`)** | **`240.8 GiB`** | **`222.4`** (`+80.2%`) | **`209.0`** (`+111.3%`) | **`174.0`** (`+74.5%`) | **`223.4`** | **`246.9`** | **`386.8`** | **`471.4`** (`+67.4%`) | **`0.531s`** |
| **V9.1 `D0` (`--no-drafts`, unified binary)** | **`60/384` `bias_hi` (`43.3 GiB`)** | **`240.0 GiB`** | **`105.1`** | `82.1` | **`108.5`** | — | **`286.6`** | **`435.6`** | **`583.2`** (`+79.9%`) | — |

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

### `2× GB300 TP=2` — V9.1 `F32 RDMA` (`TF_RDMA_BF16=0`, `RR=96`, `D0 == D1 == repeat`)

| Prompt | `DSpark ON` SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `25351c67f0b0bf0e` (`301.1 tok/s`) | `25351c67f0b0bf0e` (`149.0 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `13e3ec8c6e9a5b2b` (`268.5 tok/s`) | `13e3ec8c6e9a5b2b` (`149.4 tok/s`) | `13e3ec8c6e9a5b2b` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `28bc898a84540244` (`389.6 tok/s`) | `28bc898a84540244` (`149.6 tok/s`) | — | **EXACT MATCH** |

### `2× GB300 TP=2` — V9.1 `BF16 RDMA` (`TF_RDMA_BF16=1`, `RR=96` & `RR=128`, `D0 == D1 == repeat`)

| Prompt | `DSpark ON` (`RR=96` & `RR=128`) SHA-256 | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `bdcc5a9e9cbe6ffd` (`336.0 tok/s`) | `bdcc5a9e9cbe6ffd` (`146.9 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `9f643bc6e9600d88` (`265.6 tok/s`) | `9f643bc6e9600d88` (`147.3 tok/s`) | `9f643bc6e9600d88` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `3c85548536c50bc5` (`387.5 tok/s`) | `3c85548536c50bc5` (`145.3 tok/s`) | — | **EXACT MATCH** |

### `1× GB300 TP=1` — Unified V9.1 Binary (`D0 == D1 == repeat`, `max_tokens=256`)

| Prompt | `DSpark ON` (`70/384` Grace) SHA-256 | `DSpark OFF` (`60/384` Grace) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `12d5ee3c53d7f03e` (`209.0 tok/s`) | `12d5ee3c53d7f03e` (`82.1 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `6bec6908ad7b2532` (`174.0 tok/s`) | `6bec6908ad7b2532` (`108.5 tok/s`) | `6bec6908ad7b2532` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `19e5c188f8bfadba` (`222.4 tok/s`) | `19e5c188f8bfadba` (`105.1 tok/s`) | — | **EXACT MATCH** |
