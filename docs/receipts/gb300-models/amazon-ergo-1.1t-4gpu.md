# Amazon Ergo 1.1T (`584 GiB` MXFP4) — 4-GPU Heterogeneous Bring-Up (`2× GB300` + `2× RTX PRO 6000`)

> Built natively in Zig + CUDA on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.
> **First native TensorFold CUDA family for `Amazon-FMR/Ergo` (1.1 trillion parameters, 64 layers, 256 MXFP4 routed experts)** — running across **all 4 GPUs (`692.6 GiB` total VRAM)** of two linked DGX Station GB300 workstations.

---

## Summary

We wrote the complete native CUDA `ergo` family (`zig/src/families/ergo/` + `zig/kernels/cuda/ergo.cu` + `relu2` MXFP4 expert epilogue in `experts_mxfp4.cu`) to serve **Amazon Ergo 1.1T (`Amazon-FMR/Ergo`)** natively in TensorFold across **2× NVIDIA GB300 (`sm_103`) + 2× NVIDIA RTX PRO 6000 (`sm_120`)**:

- **Single-stream throughput (greedy, `16k` ctx):**
  - **Fast stack (`Split52` + `-Dnative-fp-decode` + Dual-HCA RoCE mailbox + CUDA Graphs):** **`25.1 tok/s` code** (`25.8` decode, **+9.2%**), **`22.1 tok/s` chat** (`23.0` repeat / `23.5` decode, **+9.1%**), **`21.8 tok/s` math** (**+9.1%**)
  - Baseline (`Split48`, NCCL, eager, SW FP4): `23.0 tok/s` code (`23.7` decode), `20.3 tok/s` chat (`21.1` repeat), `20.0 tok/s` math
- **Concurrent throughput:**
  - **Fast stack:** **`40.2 tok/s` aggregate at C2** (`20.2` med/stream, **+10.5%**), **`63.5 tok/s` aggregate at C4** (`15.9` med/stream, **+11.9%**)
  - Baseline: `36.4 tok/s` aggregate at C2 (`18.3` med/stream), `56.8 tok/s` aggregate at C4 (`14.2` med/stream)
- **Full 64-layer memory split (`584 GiB` MXFP4):**
  - `2× NVIDIA GB300 (sm_103)`: layers `0..48` (`215.25 GiB` weights / `224.2 GiB` VRAM per GPU, `26.9 GiB` free)
  - `2× NVIDIA RTX PRO 6000 (sm_120)`: layers `48..64` (`72.38 GiB` weights / `76.1 GiB` VRAM per GPU, `21.7 GiB` free)
  - Host RAM: `tok_embeddings` (`F32 [262144, 8192]`, `8 GiB`) kept host-resident via mmap
- **Load time:** **`102.0 s`** for all 64 layers across all 4 GPUs
- **Determinism:** **100% greedy SHA-256 bit-exact** across repeats (`985d2cfa875292de`) and across independent server launches (`c77e3888c33a49a7`, `985d2cfa875292de`, `86fb839f45f6ff9c`), and consistent across `C2`/`C4` concurrent batches (`759db8578fed`, `75036d89cf4c`)

---

## Architecture & Key Engineering Highlights

1. **Hybrid `TP=2 + EP=2` Parallelism (`zig/src/families/ergo/weights.zig`, `forward.zig`):**
   - **Tensor Parallel (`TP=2`):** Attention (`wqkv`, `wo`), Dense Layer 0 (`up`/`down`), Shared Expert (`shared_up_proj`, `shared_down_proj`), and `lm_head` (`262,144` vocab).
   - **Expert Parallel (`EP=2`):** 256 routed MXFP4 experts split cleanly `0..127` (rank 0) and `128..255` (rank 1). Because Ergo applies a per-expert `expert_output_norm.scale` (`F32 [256, 8192]`) after each expert's `down_proj`, `EP=2` avoids an 8× pre-norm AllReduce, preserves single-GPU numerical equivalence for `post_expert_norm`, and uploads raw MXFP4 weight + E8M0 scale slices with **zero repacking**.
   - **Fused Single-Call MoE AllReduce:** Routed `moe_out` and TP-partial `shared_out` sit contiguously in `m.s.moe_shared` (`[2, n, 8192]` FP32) and reduce in a single `ncclAllReduce` per layer.
2. **Custom Ergo CUDA Kernels (`zig/kernels/cuda/ergo.cu` + `experts_mxfp4.cu`):**
   - FP32 RMSNorm (`eps = 1e-12`), QK-norm + interleaved float64 RoPE (local sliding-window layers, `window = 512`) + NoPE global layers (every 4th layer), fused `post_norm` + variance-preserving `ErgoResidualGate` (`g = sigmoid(w)`, `r = sqrt(1+g) * exp(-0.5 * softplus(w))`) + next-layer RMSNorm, `ReLU²` activation (`tf_mxfp4_experts_up_relu2` / `tf_mxfp4_experts_prompt_up_relu2`), EP-aware sigmoid top-8 router (`scale = 2.8284271247461903`), per-expert `post_expert_norm` + weighted combine, and `shared_expert_output_norm`.
3. **Stage 6A Heterogeneous 4-GPU Pipeline (`zig/src/families/ergo/tail.zig`):**
   - Runs layers `48..64` on each station's secondary `RTX PRO 6000` (`sm_120`) inside an isolated child OS process (CDMM-safe on DGX Station GB300) using POSIX shared-memory FP32 residual hops (`~32 KiB`/token decode) and its own 2-node NCCL communicator bootstrapped over the parent's `ncclBroadcast`.

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| Head GPUs (`layers 0..48`) | `2× NVIDIA GB300` (`sm_103`, `256,703 MiB` HBM3e each) |
| Tail GPUs (`layers 48..64`) | `2× NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `97,887 MiB` GDDR7 each) |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.30.7`, `16 NET/IB` connections per rank) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA Driver API `13.2` |
| Checkpoint | `Amazon-FMR/Ergo` (`65` safetensors shards, `584 GiB` MXFP4, 64 layers) |
| Context / Parallel | `--context 16384 --parallel 4` (loaded in `102.0 s`) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`)

| Workload | Baseline (`Split48`, NCCL, Eager) | `Split52` Only | **Fast Stack (`Split52` + Native FP4 + RoCE Mailbox + CUDA Graphs)** | Speedup | SHA-256 (16-hex, 100% Bit-Exact) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | 22.99 tok/s (`23.7` dec) | 23.38 tok/s | **25.10 tok/s** (`25.8` dec) | **+9.2%** | `c77e3888c33a49a7` |
| **C1 Chat** (RoCE v2 RDMA) | 20.30 tok/s | 20.56 tok/s | **22.06 tok/s** (`22.5` dec) | **+8.7%** | `985d2cfa875292de` |
| **C1 Chat (Repeat)** | 21.12 tok/s (`21.6` dec) | 21.43 tok/s | **23.04 tok/s** (`23.5` dec) | **+9.1%** | `985d2cfa875292de` (exact) |
| **C1 Math** ($7^{100} \bmod 13$) | 19.95 tok/s | 20.25 tok/s | **21.77 tok/s** (`22.2` dec) | **+9.1%** | `86fb839f45f6ff9c` |
| **C2 Concurrent** (2 × 256 tok) | 36.40 tok/s agg | 37.30 tok/s agg | **40.24 tok/s agg** (`20.2` med) | **+10.5%** | `759db8578fed` / `75036d89cf4c` |
| **C4 Concurrent** (4 × 256 tok) | 56.78 tok/s agg | 58.57 tok/s agg | **63.54 tok/s agg** (`15.9` med) | **+11.9%** | All 4 streams exact |

See [gb300-speedups.md](gb300-speedups.md) for the full A/B breakdown across all GB300 models.

---

## Reproducible Launch Recipe

Build `tensorfold-native` with `sm_103,sm_120`:

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Doptimize=ReleaseSafe
```

**Node 1 (Rank 1 — GB300 head + RTX PRO 6000 tail):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
TF_ERGO_TAIL_DEVICE=0 TF_ERGO_TAIL_FROM=48 \
TENSORFOLD_MEMORY_RESERVE_GIB=4 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Amazon-FMR__Ergo \
  --tp 2 --rank 1 --master <RANK0_RDMA_IP> --master-port 29603 \
  --context 16384 --parallel 4
```

**Node 0 (Rank 0 — GB300 head + RTX PRO 6000 tail + HTTP API):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
TF_ERGO_TAIL_DEVICE=0 TF_ERGO_TAIL_FROM=48 \
TENSORFOLD_MEMORY_RESERVE_GIB=4 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Amazon-FMR__Ergo \
  --tp 2 --rank 0 --master <RANK0_RDMA_IP> --master-port 29603 \
  --host 127.0.0.1 --port 8081 --context 16384 --parallel 4
```

For fast single-GPU kernel verification, set `TF_ERGO_LAYERS=4` without `--tp` or `TF_ERGO_TAIL_*`.
