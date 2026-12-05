# Tencent Hy4-flash-FP8 (`267.4 GiB`, 1M Context + Built-In `DFly2` + Engram) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> **To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).**
> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0).

---

## Summary

Enabling `sm_103` in TensorFold's `hy4_flash` W8A16 CUDA family (`zig/src/families/hy4_flash/fp8/native.zig`) unlocks **Tencent `Hy4-flash-FP8`** (`267.4 GiB`, 512 routed LatentMoE experts, 1M context window, built-in 5-layer `DFly2` speculative decoding, and host-resident Engram tables) across **2× NVIDIA GB300 (`sm_103`)** linked over dual-rail RoCE v2 (`TF_TP_ROCE_FAST=1`, `NCCL 2.30.7`).

- **Single-stream with built-in 5-layer `DFly2`:** **`152.2 tok/s` math** (`2.09×` over plain), **`128.3 tok/s` code** (`1.77×`), **`118.3 tok/s` chat** (`1.63×`)
- **Speedup vs upstream `2× GB10` baseline (`40.2` drafted / `27.4` plain):** **`2.94–3.79×` faster** drafted, **`2.65×` faster** plain (`72.6–72.7 tok/s`)
- **Concurrent throughput (C8):** **`415.1 tok/s` aggregate** (`53.8 tok/s` median/stream)
- **Memory per GB300:** **`80.10 GiB` model (`88.4 GiB` VRAM)** — leaving **`160.3 GiB` free per GPU** (with a `77.9 GiB` prompt cache + resident Engram in host RAM)
- **Exactness:** **100% SHA-256 bit-exact match** between `DFly2` drafted and plain (`--no-drafts`) across all 4 prompts (`code`, `chat`, `math`, `prefill_2k`) plus repeat determinism

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPUs | `2× NVIDIA GB300` (`sm_103`, `256,703 MiB` HBM3e each), 1 per DGX Station |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.30.7`, `TF_TP_ROCE_FAST=1`, 1 poller, 150 ns stagger) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA Driver API `13.2` |
| Checkpoint | `tencent/Hy4-flash-FP8` (`148` shards, `267.4 GiB`, full W8A16 precision `--precision full`) |
| Engram & KV | `TF_HY4_ENGRAM_MODE=resident` (in host RAM), `TF_HY4_SHARD_REP=1`, paged `bf16` KV (`1,032 × 256`-tok pages, `3.59 GiB` arena) |
| Context / Parallel | `--context 32768 --parallel 8` (loaded in `57.9 s`) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`)

| Workload | `DFly2` Drafted | Plain (`--no-drafts`) | Speedup | SHA-256 (16-hex, Drafted == Plain) |
| :--- | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | **128.26 tok/s** | 72.62 tok/s | **1.77×** | `67ef9378f940bcde` (exact) |
| **C1 Chat** (RoCE v2 RDMA) | **118.25 tok/s** | 72.68 tok/s | **1.63×** | `f77bfe1aa763fe99` (exact + repeat) |
| **C1 Math** ($7^{100} \bmod 13$) | **152.21 tok/s** | 72.72 tok/s | **2.09×** | `04d7352c0444ac8d` (exact) |
| **Prefill 1.7k** (`1,655` in + `32` out) | **`0.418 s` wall** | `0.608 s` wall | **1.45×** | `2aa0afe38bb94d7f` (exact) |
| **C2 Concurrent** (2 × 256 tok) | **173.07 tok/s agg** (`87.91` med) | 135.90 tok/s agg (`67.98` med) | **1.27×** | — |
| **C4 Concurrent** (4 × 256 tok) | **280.81 tok/s agg** (`71.71` med) | 243.96 tok/s agg (`61.00` med) | **1.15×** | — |
| **C8 Concurrent** (8 × 256 tok) | **415.06 tok/s agg** (`53.75` med) | 415.06 tok/s agg (`51.90` med) | 1.00× | — |

---

## Reproducible Launch Recipe

Build `tensorfold-native` for `sm_103`:

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Doptimize=ReleaseFast
```

Stage a shared 32-byte rank secret (`chmod 600 /path/to/rank.key`) on both hosts, then launch rank 1 and rank 0:

**Node 1 (Rank 1):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TF_HY4_ENGRAM_MODE=resident TF_HY4_SHARD_REP=1 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Hy4-flash-FP8 \
  --precision full --tp 2 --rank 1 --master <RANK0_RDMA_IP> --master-port 29592 \
  --context 32768 --parallel 8
```

**Node 0 (Rank 0 API Server):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TF_HY4_ENGRAM_MODE=resident TF_HY4_SHARD_REP=1 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/Hy4-flash-FP8 \
  --precision full --tp 2 --rank 0 --master <RANK0_RDMA_IP> --master-port 29592 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 8
```

Add `--no-drafts` on both ranks to verify bit-exact parity against plain decoding.
