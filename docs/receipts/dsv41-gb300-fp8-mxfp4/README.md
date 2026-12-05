# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (2× NVIDIA GB300, TP=2)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **2× NVIDIA GB300 (TP=2, dual-rail RoCE v2 RDMA)**.

## Architecture & Kernel Summary

- **Dense FP8 + BF16 (`zig/kernels/cuda/dsv41_fp8.cu`, `zig/src/families/dsv41/fp8_linear.zig`):**
  - Zero-SMEM `BN=32` (`4 warps × 8 cols`, 128 threads/CTA = exact 32-column FP8 scale block) `sm_103a` `cvt.rn.bf16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core kernels reading checkpoint row-major layout directly (zero weight repacking, zero register spills).
  - Weight-once `UE8M0` scaling before the row loop across `m8` (`70` regs, `HALF_M`), `r1` (`72` regs), `r2` (`80` regs), and true single-pass 64-row `r4` (`146` regs), guaranteeing bit-for-bit identical dequantization from `M=1` through `M=64` and prefill.
  - Double-buffered `ld.global.cs.v4.u32` streaming loads, Split-K targeting `>=960` CTAs/launch (capped at 8) with PTX `fence.acq_rel.gpu` + `atom.acq_rel.gpu.global.add.s32` + `st.release.gpu` barriers, Blackwell PDL (`griddepcontrol.wait` / `launch_dependents`), and optional fused interleaved RoPE on `wq_b`.
  - Native CUDA router gate (`tf_dsv41_router_gate`, `52` regs) unlocking `TF_DS_ROUND_ROWS=48/64` past the Triton `_rowmm_parts` AOT row cap, plus alignment-agnostic `tf_dsv41_kv_norm_rope` and `tf_dsv41_rope_heads`.
- **MXFP4 Routed + FP8 Shared Experts (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/mxfp4_experts.zig`):**
  - Dedicated low-register `BN=32` 100% FP32 MMA decode kernels: `gu_m8` (`72` regs) / `dn_m8` (`42` regs) for `R <= 8`, and single-pass `gu_m16` (`94` regs) / `dn_m16` (`62` regs) for `R > 8` so hot experts with up to 16 routed tokens read MXFP4 weights once with zero spills and bit-exact FP32 parity.
  - Parallel single-CTA deterministic grouping (`tf_dsv41_mxfp4_group_decode`, `32` regs), lean `BN=32` weight-once `shared_fp8_gu_{m8,r1,r2,r4}` overlapped with `sh_w2` on a dedicated parallel CUDA stream (`rd.par`) concurrently with routed MXFP4 experts, and deterministic slot-order combine.
- **Engram Host Pipeline (`zig/src/families/dsv41/{engram_io,prompt,round,model}.zig`):**
  - Pinned host staging buffer (`cuMemHostAlloc`) + dual per-layer device input buffers (`rd.e_in[2]`) enabling non-blocking async H2D uploads (`~0.014 ms` vs `6.84 ms` pageable sync).
  - Staggered Linux AIO submission (`TF_DS_ENGRAM_AIO=1`): Layer 14 AIO reads are submitted right after Stretch 1 (`L1..L13`) launches, hiding Layer 14 `io_submit` + NVMe I/O behind GPU execution.
  - Opt-in RAM-mapped mode (`TF_DS_ENGRAM_MMAP=1`): decodes directly from `MAP_SHARED` page cache into pinned host memory and launches all 40 layers + LM head in a single unified CUDA graph.
- **DSpark & Loader (`zig/src/families/dsv41/{weights,plan,checkpoint,config,draft,round,prompt,model}.zig`):**
  - Release FP8+MXFP4 rank cache format (`"fp8-mxfp4"`), automatic load-time `BF16 -> FP16` conversion for official MTP `markov_head.head.weight` and `confidence_head.proj.weight`, and `Model.open` thread-state initialization fix.

## Hardware & Memory Footprint

- **Cluster:** 2× NVIDIA DGX Station GB300 (1× GB300 per node, `sm_103a`, 256 GiB HBM3e/GPU), TP=2 over dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`.
- **VRAM per GPU (TP=2):** `148.71 GiB` model weights + `5.2 GiB` decode/prompt arena (`91.6 GiB` free HBM3e/GPU at `131,072` context, `16` parallel streams, DSpark ON, Engram ON). Zero Python sidecar.

## Standardized Benchmark Results (`max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`)

| Benchmark | EXL3 2.7bpw (2× GB300 TP=2) | Initial FP8+MXFP4 (`v3`) | Tuned FP8+MXFP4 (`AIO`, `RR=32`) | Tuned FP8+MXFP4 (`AIO`, `RR=64`) | Tuned FP8+MXFP4 (`MMAP=1`, `RR=64` warm) | Tuned FP8+MXFP4 (`--no-drafts`) |
|---|---:|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `303.4` | `348.2` | `351.1` | **`359.8`** (`+27.6%` vs EXL3) | **`145.4`** (`+25.7%` vs `v3`) |
| **C1 code (`tok/s`)** | `238.6` | `246.4` | `287.2` | `299.8` | **`309.8`** (`+29.8%` vs EXL3) | **`142.7`** (`+25.5%` vs `v3`) |
| **C1 chat (`tok/s`)** | `181.2` | `206.5` | `241.7` | `241.8` | **`248.0`** (`+36.9%` vs EXL3) | **`143.7`** (`+25.6%` vs `v3`) |
| **Prefill 1.7k (`1664 prompt + 32 gen`)** | — | `0.451s` | `0.426s` | — | **`0.364s`** | — |
| **C2 aggregate (`tok/s`)** | — | `319.0` | `382.1` (`191.8` med) | `375.2` | **`389.7`** (`195.7` med) | — |
| **C4 aggregate (`tok/s`)** | — | `465.8` | `533.0` (`134.4` med) | `519.9` | **`551.2`** (`139.0` med) | — |
| **C8 aggregate (`tok/s`)** | — | `627.7` | **`700.2`** (`88.1` med) | `672.0` | `683.0` (`RR=32`) | — |
| **C16 aggregate (`tok/s`)** | `551.3` | `781.9` | `807.3` (`51.0` med) | **`810.5`** (`+47.0%` vs EXL3) | `790.9` | — |

Recommended serving knobs on `2× GB300 TP=2`:
- **General-purpose (zero cold-start penalty, peak C8–C16):** `TF_DS_GRAPHS=1 TF_DS_HC_SIDE=1 TF_DS_L2_PREFETCH=0 TF_DS_ENGRAM_AIO=1 TF_DS_ROUND_ROWS=32` (leave `TF_DS_ROUND_MS` unset).
- **Peak C1–C4 latency & prefill on >=384 GiB hosts (warm Engram page cache):** add `TF_DS_ENGRAM_MMAP=1 TF_DS_ROUND_ROWS=64` (with `TF_DS_ROUND_MS` configured for 1..64 rows when pairing `RR=64` with high concurrency).

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

Every tuned configuration — `DSpark ON` (`AIO RR=32`, `AIO RR=64`, `MMAP=1 RR=32`, `MMAP=1 RR=64`), `DSpark OFF` (`--no-drafts`), and repeat runs — produces **100% identical SHA-256 hashes**:

| Prompt | `DSpark ON` (`AIO` / `MMAP` / `RR=32` / `RR=64`) SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `3455f72c755478f4` (`287.2–309.8 tok/s`) | `3455f72c755478f4` (`142.7 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `d856ef4ed4cd0f00` (`241.7–248.0 tok/s`) | `d856ef4ed4cd0f00` (`143.7 tok/s`) | `d856ef4ed4cd0f00` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `a3b7d301fb3319bd` (`348.2–359.8 tok/s`) | `a3b7d301fb3319bd` (`145.4 tok/s`) | — | **EXACT MATCH** |
