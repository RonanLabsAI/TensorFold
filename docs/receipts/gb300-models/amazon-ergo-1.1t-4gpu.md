# Amazon Ergo 1.1T (`584 GiB` MXFP4) — 4-GPU Heterogeneous Bring-Up (`2× GB300` + `2× RTX PRO 6000`)

> Built natively in Zig + CUDA on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.
> **First native TensorFold CUDA family for `Amazon-FMR/Ergo` (1.1 trillion parameters, 64 layers, 256 MXFP4 routed experts)** — running across **all 4 GPUs (`692.6 GiB` total VRAM)** of two linked DGX Station GB300 workstations.

---

## Summary

We wrote the complete native CUDA `ergo` family (`zig/src/families/ergo/` + `zig/kernels/cuda/ergo.cu` + `relu2` MXFP4 expert epilogue in `experts_mxfp4.cu`) and accelerated it with Fleet v2's `sm_103a` hardware scaled MXFP4 decode (`cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0`), dual-HCA RoCE RDMA mailbox all-gather, and per-shape CUDA Graphs across **2× NVIDIA GB300 (`sm_103a`) + 2× NVIDIA RTX PRO 6000 (`sm_120`)**:

- **Single-stream throughput (greedy, `16k` ctx, `256` tok):**
  - **Fleet v2 (`Split52` + `sm_103a` Scaled MXFP4 + Dual-HCA RoCE Mailbox + CUDA Graphs):** **`25.82 tok/s` code** (**`+12.3%`** vs baseline `22.99`), **`22.97 tok/s` chat** (**`+13.2%`** vs `20.30`), **`21.97 tok/s` math** (**`+10.1%`** vs `19.95`)
  - v1 Fast stack (`Split52` + Native FP4 + RoCE Mailbox + CUDA Graphs): `25.10 tok/s` code, `22.06 tok/s` chat (`23.04` repeat), `21.77 tok/s` math
  - Baseline (`Split48`, NCCL, eager, SW FP4): `22.99 tok/s` code, `20.30 tok/s` chat, `19.95 tok/s` math
- **Concurrent throughput:**
  - **Fleet v2:** **`41.54 tok/s` aggregate at C2** (`20.84` med/stream, **`+14.1%`** vs baseline), **`64.46 tok/s` aggregate at C4** (`16.14` med/stream, **`+13.5%`** vs baseline!)
  - v1 Fast stack: `40.24 tok/s` C2, `63.54 tok/s` C4
  - Baseline: `36.40 tok/s` C2, `56.78 tok/s` C4
- **Full 64-layer memory split (`584 GiB` MXFP4, `TF_ERGO_TAIL_FROM=52`):**
  - `2× NVIDIA GB300 (sm_103a)`: layers `0..52` (~`233 GiB` weights per GPU on HBM3e)
  - `2× NVIDIA RTX PRO 6000 (sm_120)`: layers `52..64` (~`54 GiB` weights per GPU on GDDR7)
  - Host RAM: `tok_embeddings` (`F32 [262144, 8192]`, `8 GiB`) kept host-resident via mmap
- **Load time:** **`~102–107 s`** for all 64 layers across all 4 GPUs
- **Determinism:** **100% greedy SHA-256 bit-exact** across Fleet v2 == v1 Fast Stack == Baseline (`c77e3888c33a49a7` code, `985d2cfa875292de` chat + repeat, `86fb839f45f6ff9c` math)

---

## Architecture & Key Engineering Highlights

1. **Hybrid `TP=2 + EP=2` Parallelism (`zig/src/families/ergo/weights.zig`, `forward.zig`):**
   - **Tensor Parallel (`TP=2`):** Attention (`wqkv`, `wo`), Dense Layer 0 (`up`/`down`), Shared Expert (`shared_up_proj`, `shared_down_proj`), and `lm_head` (`262,144` vocab).
   - **Expert Parallel (`EP=2`):** 256 routed MXFP4 experts split cleanly `0..127` (rank 0) and `128..255` (rank 1). Because Ergo applies a per-expert `expert_output_norm.scale` (`F32 [256, 8192]`) after each expert's `down_proj`, `EP=2` avoids an 8× pre-norm AllReduce, preserves single-GPU numerical equivalence for `post_expert_norm`, and uploads raw MXFP4 weight + E8M0 scale slices with **zero repacking**.
   - **Zero-Copy Dual-HCA RoCE RDMA Mailbox + CUDA Graphs:** Replaces all 128 NCCL AllReduces/token for decode (`<= 1 MiB`) with CUDA-graph-capturable RoCE RDMA mailbox all-gather (`roce_gather` + `tf_ergo_sum_ranks2_f32`) plus per-shape CUDA Graph capture/replay on both GB300 head and RTX PRO 6000 tail (`TF_ERGO_NO_GRAPHS=1` opt-out).
2. **Custom Ergo CUDA Kernels (`zig/kernels/cuda/ergo.cu` + `experts_mxfp4.cu`):**
   - FP32 RMSNorm (`eps = 1e-12`), QK-norm + interleaved float64 RoPE (local sliding-window layers, `window = 512`) + NoPE global layers (every 4th layer), fused `post_norm` + variance-preserving `ErgoResidualGate`, `ReLU²` activation (`tf_mxfp4_experts_up_relu2` / `tf_mxfp4_experts_prompt_up_relu2`) with Blackwell `sm_103a` single-instruction `cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0` (guarded for exact NaN-scale `255` semantics), EP-aware sigmoid top-8 router, and per-expert `post_expert_norm`.
3. **Heterogeneous 4-GPU Pipeline (`zig/src/families/ergo/tail.zig`):**
   - Runs layers `52..64` on each station's secondary `RTX PRO 6000` (`sm_120`) inside an isolated child OS process (CDMM-safe on DGX Station GB300) using POSIX shared-memory FP32 residual hops (`~32 KiB`/token decode) and its own 2-node NCCL + RoCE mailbox communicator.

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| Head GPUs (`layers 0..52`) | `2× NVIDIA GB300` (`sm_103a`, `256,703 MiB` HBM3e each) |
| Tail GPUs (`layers 52..64`) | `2× NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `97,887 MiB` GDDR7 each) |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.32.3`, `TF_TP_ROCE_FAST=1`, `TF_TP_MAILBOX_MAX_KB=1024`) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA `13.2` |
| Checkpoint | `Amazon-FMR/Ergo` (`65` safetensors shards, `584 GiB` MXFP4, 64 layers) |
| Context / Parallel | `--context 16384 --parallel 4` (loaded in `107 s`) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`)

| Workload | Baseline (`Split48`, NCCL, Eager) | v1 Fast Stack (`Split52` + RoCE + Graphs) | **Fleet v2 (`Split52` + `sm_103a` Scaled MXFP4 + RoCE + Graphs)** | Total Gain vs Baseline | SHA-256 (16-hex, 100% Bit-Exact) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | `22.99 tok/s` | `25.10 tok/s` | **`25.82 tok/s`** | **`+12.3%`** | `c77e3888c33a49a7` |
| **C1 Chat** (RoCE v2 RDMA) | `20.30 tok/s` | `22.06 tok/s` (`23.04` rep) | **`22.97 tok/s`** | **`+13.2%`** | `985d2cfa875292de` (exact + repeat) |
| **C1 Math** ($7^{100} \bmod 13$) | `19.95 tok/s` | `21.77 tok/s` | **`21.97 tok/s`** | **`+10.1%`** | `86fb839f45f6ff9c` |
| **C2 Concurrent** (2 × 256 tok) | `36.40 tok/s agg` | `40.24 tok/s agg` | **`41.54 tok/s agg`** (`20.84` med) | **`+14.1%`** | Exact |
| **C4 Concurrent** (4 × 256 tok) | `56.78 tok/s agg` | `63.54 tok/s agg` | **`64.46 tok/s agg`** (`16.14` med) | **`+13.5%`** | Exact |

See [gb300-speedups.md](gb300-speedups.md) for the full Fleet v2 A/B breakdown across all GB300 models.

---

## Reproducible Launch Recipe (Fastest Bit-Exact `Split52` Config)

Build `tensorfold-native` with `sm_103a,sm_120` and native FP decode (`nvcc 13.2+`):

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast
```

Stage a shared 32-byte rank secret (`chmod 600 /path/to/rank.key`) on both hosts:

**Node 1 (Rank 1 — GB300 head `0..52` + RTX PRO 6000 tail `52..64`):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
TF_ERGO_TAIL_DEVICE=0 TF_ERGO_TAIL_FROM=52 \
TENSORFOLD_MEMORY_RESERVE_GIB=4 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Amazon-FMR__Ergo \
  --tp 2 --rank 1 --master <RANK0_RDMA_IP> --master-port 29603 \
  --context 16384 --parallel 4
```

**Node 0 (Rank 0 — GB300 head `0..52` + RTX PRO 6000 tail `52..64` + HTTP API):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
TF_ERGO_TAIL_DEVICE=0 TF_ERGO_TAIL_FROM=52 \
TENSORFOLD_MEMORY_RESERVE_GIB=4 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Amazon-FMR__Ergo \
  --tp 2 --rank 0 --master <RANK0_RDMA_IP> --master-port 29603 \
  --host 127.0.0.1 --port 8081 --context 16384 --parallel 4
```

For fast single-GPU kernel verification, set `TF_ERGO_LAYERS=4` without `--tp` or `TF_ERGO_TAIL_*`.
