# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (2× NVIDIA GB300, TP=2)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **2× NVIDIA GB300 (TP=2, dual-rail RoCE v2 RDMA)**.

## Architecture & Kernel Summary

- **Dense FP8 + BF16 (`zig/kernels/cuda/dsv41_fp8.cu`, `zig/src/families/dsv41/fp8_linear.zig`):**
  - Native `sm_103a` `cvt.rn.bf16x2.e4m3x2` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Core kernels reading checkpoint row-major layout directly (zero weight repacking).
  - `BN=32` (64 threads/CTA = exact 32-column FP8 scale block), double-buffered `ld.global.cs.v4.u32` streaming loads, Split-K targeting `>=480` CTAs/launch with PTX `fence.acq_rel.gpu` + `atom.acq_rel.gpu.global.add.s32` + `st.release.gpu` barriers, Blackwell PDL (`griddepcontrol.wait` / `launch_dependents`), and optional fused interleaved RoPE on `wq_b`.
  - Alignment-agnostic `tf_dsv41_kv_norm_rope` and `tf_dsv41_rope_heads` handling odd row counts and multi-stream ring offsets.
- **MXFP4 Routed + FP8 Shared Experts (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/mxfp4_experts.zig`):**
  - Native `sm_103a` `cvt.rn.bf16x2.e2m1x2` + `mma.sync.aligned.m16n8k16` reading packed `[E, N, K/2]` nibbles and `[E, N, K/32]` `UE8M0` scales directly.
  - Parallel single-CTA deterministic grouping (`tf_dsv41_mxfp4_group_decode`), `BN=64` zero-spill streaming gate+up+SwiGLU and down kernels (`SK=1` batch-invariant routed path across `R=1..64`), `SK=10` FP8 shared expert, and deterministic slot-order combine.
- **DSpark & Loader (`zig/src/families/dsv41/{weights,plan,checkpoint,config,draft,round,prompt,model}.zig`):**
  - Release FP8+MXFP4 rank cache format (`"fp8-mxfp4"`), automatic load-time `BF16 -> FP16` conversion for official MTP `markov_head.head.weight` and `confidence_head.proj.weight` (`~77%` DSpark draft acceptance), and `Model.open` thread-state initialization fix.

## Hardware & Memory Footprint

- **Cluster:** 2× NVIDIA DGX Station GB300 (1× GB300 per node, `sm_103a`, 256 GiB HBM3e/GPU), TP=2 over dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`.
- **VRAM per GPU (TP=2):** `148.71 GiB` model weights + `5.2 GiB` decode/prompt arena (`91.6 GiB` free HBM3e/GPU at `131,072` context, `16` parallel streams, DSpark ON, Engram ON). Zero Python sidecar.

## Standardized Benchmark Results (`max_tokens=256`, `temperature=0`, `seed=42`, `ROUND_ROWS=32`)

| Benchmark | EXL3 2.7bpw (2× GB300 TP=2) | Official FP8+MXFP4 (`default ROUND_MS`) | Official FP8+MXFP4 (`GB300 ROUND_MS`) | Official FP8+MXFP4 (`GB300 flat ROUND_MS`) | Official FP8+MXFP4 (`--no-drafts`) |
|---|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `294.6` | `303.4` | **`307.7`** (`+9.2%` vs EXL3) | `115.7` |
| **C1 code (`tok/s`)** | `238.6` | `237.1` | **`246.4`** (`+3.3%` vs EXL3) | `240.6` | `113.7` |
| **C1 chat (`tok/s`)** | `181.2` | `193.5` | **`206.5`** (`+14.0%` vs EXL3) | `205.9` | `114.4` |
| **Prefill 1.7k (`1664 prompt + 32 gen`)** | — | — | `0.467s` wall | **`0.451s`** wall | — |
| **C2 aggregate (`tok/s`)** | — | `312.4` (`158.9` med) | **`319.0`** (`163.7` med) | `315.9` (`162.2` med) | — |
| **C4 aggregate (`tok/s`)** | — | `462.0` (`116.8` med) | **`465.8`** (`119.8` med) | `447.0` (`116.3` med) | — |
| **C8 aggregate (`tok/s`)** | — | **`627.7`** (`80.3` med) | `608.8` (`77.8` med) | `579.8` (`74.3` med) | — |
| **C16 aggregate (`tok/s`)** | `551.3` | **`781.9`** (`+41.8%` vs EXL3) | `755.6` (`47.7` med) | `779.2` (`49.2` med) | — |

Recommended `TF_DS_ROUND_MS` for `2× GB300 TP=2` latency-optimized C1–C4 serving:
```text
TF_DS_ROUND_MS=9.0,9.5,10.0,10.5,11.0,11.5,12.0,12.5,13.0,13.5,14.0,14.5,15.0,15.5,16.0,16.5,17.0,17.5,18.0,18.5,19.0,19.5,20.0,20.5
```
(Leave `TF_DS_ROUND_MS` unset for peak C8–C16 aggregate throughput: `627.7` / `781.9 tok/s`.)

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

| Prompt | `DSpark ON` SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `b16f4d12e10ea0ac` (`246.4 tok/s`) | `b16f4d12e10ea0ac` (`113.7 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `aefa4c3cea1443c3` (`206.5 tok/s`) | `aefa4c3cea1443c3` (`114.4 tok/s`) | `aefa4c3cea1443c3` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `a7c259224d263b80` (`303.4 tok/s`) | `a7c259224d263b80` (`115.7 tok/s`) | — | **EXACT MATCH** |
