# Muse-Spark-Open-816B-A42B (`EXL3 1.8bpw`) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs. Built with Muse Spark Open (Meta Muse Model License).

---

## Summary

Enabling `sm_103` in TensorFold's hand-written CUDA `muse_spark` family (`zig/src/families/muse_spark/config.zig` + `native.zig` + `exl3.zig`) and **auto-enabling the 152-SM GB300 EXL3 decode plan** (`TF_EXL3_GB300_PLAN`, zero overrides) unlocks **816B-parameter (`42B` active) `Muse-Spark-Open-816B-A42B-EXL3-1.8bpw`** across **2× NVIDIA GB300 (`sm_103a`)** linked over dual-rail RoCE v2 (`TF_TP_ROCE_FAST=1`, NCCL 2.32.3):

- **Single-stream plain decode (zero GB300 overrides, Fleet v2 auto-ON `GB300_PLAN`):**
  - **C1 Code:** **`39.58 tok/s`** (**`+7.7%`** vs v1 stock `36.75`)
  - **C1 Chat:** **`38.68 tok/s`** cold / **`39.39 tok/s`** warm repeat (**`+4.3%`** vs v1 stock `37.10`)
  - **C1 Math:** **`36.60 tok/s`** (**`+4.7%`** vs v1 stock `34.96`)
- **Aggregate throughput:** **`64.62 tok/s` at C2** (**`+5.7%`** vs `61.16`), **`102.53 tok/s` at C4** (`107.37` with `TF_EXL3_GB300_PLAN=0` stock 48-SM plan)
- **Memory per GB300:** **`88.8 GiB` weights / `95.82 GiB` model (`99.7 GiB` VRAM)** — leaving **`149.5 GiB` free per GPU** at `32,768` context (`89.9 s` total load, `55 s` for 62/62 layers)
- **Determinism:** **100% greedy SHA-256 bit-exact** on repeat (`5e160007e22a969f` auto-ON GB300 plan; `67d046fc1e6d610f` stock 48-SM plan via `TF_EXL3_GB300_PLAN=0`)

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPUs | `2× NVIDIA GB300` (`sm_103a`, `256,703 MiB` HBM3e each), 1 per DGX Station |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.32.3`, `TF_TP_ROCE_FAST=1`, 1 poller, 150 ns stagger) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA Driver API `13.2` |
| Checkpoint | `ajensenwaud/Muse-Spark-Open-816B-A42B-EXL3-1.8bpw` (`rev 38ad2925945840c3a677bd3f213867d30368636c`) |
| Runtime | `tensorfold-native` (rank 0) + `tf-muse follow` (rank 1), compiled `-Dsm=103,120 -Dnative-fp-decode=true` |
| Context / Parallel | `--context 32768 --parallel 4 --prompt-cache-gib 1` (zero GB300 tuning overrides) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`, Plain Decode)

| Workload | v1 Stock 48-SM Plan | **Fleet v2 Auto-ON GB300 Plan (Zero Overrides)** | Gain | Fleet v2 SHA-256 (16-hex) |
| :--- | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | `36.75 tok/s` | **`39.58 tok/s`** | **`+7.7%`** | `bc6956bb544c6ddc` |
| **C1 Chat** (RoCE v2 RDMA) | `37.10 tok/s` | **`38.68 tok/s`** | **`+4.3%`** | `5e160007e22a969f` |
| **C1 Chat (Warm Cache Repeat)** | `40.98 tok/s` | **`39.39 tok/s`** | — | `5e160007e22a969f` (exact repeat) |
| **C1 Math** ($7^{100} \bmod 13$) | `34.96 tok/s` | **`36.60 tok/s`** | **`+4.7%`** | `2ae63d38095e9242` |
| **C2 Concurrent** (2 × 256 tok) | `61.16 tok/s agg` | **`64.62 tok/s agg`** (`33.1` med) | **`+5.7%`** | — |
| **C4 Concurrent** (4 × 256 tok) | **`107.37 tok/s agg`** | `102.53 tok/s agg` (`26.5` med) | `-4.5%` | — |

*Optional overrides:* Set `TF_EXL3_GB300_PLAN=0` to revert to the stock 48-SM plan (exact stock hashes `67d046fc1e6d610f` and `107.4 tok/s` C4). Optional expert split-K (`TF_EXL3_EXPERT_GKS=8 TF_EXL3_EXPERT_DKS=4`) lifts warm C1 chat up to `41.93 tok/s` at a tradeoff to C4 (`97.1 tok/s`) and remains opt-in.

*Note: Plain decode only (no drafter served, following upstream TensorFold's licensing policy for Muse Spark Open).*

---

## Reproducible Launch Recipe (Zero GB300 Tuning Overrides)

Build both rank-0 (`tensorfold-native`) and rank-1 (`tf-muse`) for `sm_103a`:

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast
zig build tf-muse -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast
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
