# Muse-Spark-Open-816B-A42B (`EXL3 1.8bpw`) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> **To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).**
> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0). Built with Muse Spark Open (Meta Muse Model License).

---

## Summary

Enabling `sm_103` in TensorFold's hand-written CUDA `muse_spark` family (`zig/src/families/muse_spark/config.zig` + `native.zig`) unlocks **816B-parameter (`42B` active) `Muse-Spark-Open-816B-A42B-EXL3-1.8bpw`** across **2× NVIDIA GB300 (`sm_103`)** linked over dual-rail RoCE v2 (`TF_TP_ROCE_FAST=1`, NCCL 2.30.7).

- **Plain decode (no drafter):** **`36.8–37.1 tok/s`** cold (`40.98 tok/s` warm prompt cache)
- **Aggregate throughput:** **`61.16 tok/s` at C2**, **`107.37 tok/s` at C4** (`27.69 tok/s` median per stream)
- **Memory per GB300:** **`88.8 GiB` weights / `95.82 GiB` model (`99.7 GiB` VRAM)** — leaving **`149.5 GiB` free per GPU** at `32,768` context
- **Determinism:** **100% greedy SHA-256 bit-exact** on repeat (`67d046fc1e6d610f`)

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPUs | `2× NVIDIA GB300` (`sm_103`, `256,703 MiB` HBM3e each), 1 per DGX Station |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.30.7`, `TF_TP_ROCE_FAST=1`, 1 poller, 150 ns stagger) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA Driver API `13.2` |
| Checkpoint | `ajensenwaud/Muse-Spark-Open-816B-A42B-EXL3-1.8bpw` (`rev 38ad2925945840c3a677bd3f213867d30368636c`) |
| Runtime | `tensorfold-native` (rank 0) + `tf-muse follow` (rank 1), compiled `-Dsm=103,120` |
| Context / Parallel | `--context 32768 --parallel 4 --prompt-cache-gib 1` |
| Load time | `87.5 s` total (`54 s` for all `62/62` layers) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`, Plain Decode)

| Workload | Tokens | Throughput | Median / Stream | SHA-256 (16-hex) |
| :--- | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | 256 | **36.75 tok/s** | 36.75 tok/s | `8e7992bfe986d11c` |
| **C1 Chat** (RoCE v2 RDMA) | 256 | **37.10 tok/s** | 37.10 tok/s | `67d046fc1e6d610f` |
| **C1 Chat (Warm Cache Repeat)** | 256 | **40.98 tok/s** | 40.98 tok/s | `67d046fc1e6d610f` (exact match) |
| **C1 Math** ($7^{100} \bmod 13$) | 256 | **34.96 tok/s** | 34.96 tok/s | `c3a4e9f9b3d37e60` |
| **C2 Concurrent** (2 × 256 tok) | 512 | **61.16 tok/s agg** | 31.71 tok/s | — |
| **C4 Concurrent** (4 × 256 tok) | 1,024 | **107.37 tok/s agg** | 27.69 tok/s | — |
| **Prefill 1.8k** (1,777 in + 32 out) | 1,809 | `2.975 s` wall | — | `19785aa1556f5aea` |

*GB300 152-SM EXL3 tuning A/B (`TF_EXL3_GB300_PLAN=1 TF_EXL3_EXPERT_GKS=8 TF_EXL3_EXPERT_DKS=4`):* lifts single-stream chat to **`37.98 tok/s`** cold (**+2.4%**) / **`41.93 tok/s`** warm (**+2.3%**, deterministic `437f2eaab7ec6179`) and C1 math to **`35.24 tok/s`** (+0.8%), while trading off batched C4 throughput (`107.37 → 97.12 tok/s`) due to larger split-K partial reduction (`z`) on multi-row batches. Use stock expert splits (`GKS=4, DKS=1`) for batched serving and opt into `DKS=4` only for single-stream latency.

*Note: Plain decode only (no drafter served, following upstream TensorFold's licensing policy for Muse Spark Open).*

---

## Reproducible Launch Recipe

Build both rank-0 (`tensorfold-native`) and rank-1 (`tf-muse`) for `sm_103`:

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Doptimize=ReleaseFast
zig build tf-muse -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Doptimize=ReleaseFast
```

Stage a shared 32-byte rank secret (`chmod 600 /path/to/rank.key`) on both hosts.

**Node 1 (Rank 1 Follower):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_TP_WORLD=2 TF_TP_RANK=1 TF_TP_MASTER=<RANK0_RDMA_IP> TF_TP_PORT=29591 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tf-muse follow /path/to/Muse-Spark-Open-816B-A42B-EXL3-1.8bpw
```

**Node 0 (Rank 0 API Server):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_TP_WORLD=2 TF_TP_RANK=0 TF_TP_MASTER=<RANK0_RDMA_IP> TF_TP_PORT=29591 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Muse-Spark-Open-816B-A42B-EXL3-1.8bpw \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 4 --prompt-cache-gib 1
```
