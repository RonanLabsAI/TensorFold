# Tencent Hy4-flash-FP8 (`267.4 GiB`, 1M Context + Built-In `DFly2` + Engram) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.

---

## Summary

Enabling `sm_103` in TensorFold's `hy4_flash` W8A16 CUDA family (`zig/src/families/hy4_flash/fp8/native.zig`) unlocks **Tencent `Hy4-flash-FP8`** (`267.4 GiB`, 512 routed LatentMoE experts, 1M context window, built-in 5-layer `DFly2` speculative decoding, and host-resident Engram tables) across **2× NVIDIA GB300 (`sm_103`)** linked over dual-rail RoCE v2 (`TF_TP_ROCE_FAST=1`, `NCCL 2.30.7`).

- **Single-stream with built-in 5-layer `DFly2` + Hardware FP8 (`-Dnative-fp-decode`, `sm_103a` `cvt.rn.bf16x2.e4m3x2`):** **`175.5 tok/s` math** (**+15.8%** over SW FP8, **`4.36×`** vs upstream `2× GB10`), **`147.5 tok/s` code** (**+16.2%**), **`136.8 tok/s` chat** (**+16.3%**)
- **Concurrent throughput (C8, `-Dnative-fp-decode`):** **`494.1 tok/s` aggregate** (`64.5 tok/s` median/stream, **+19.0%** over `415.1 tok/s` SW FP8)
- **Software FP8 baseline (`DFly2` / plain):** `152.2` math / `128.3` code / `118.3` chat drafted (`72.6–72.7` plain), `415.1` C8 aggregate
- **Memory per GB300:** **`80.10 GiB` model (`88.4 GiB` VRAM)** — leaving **`160.3 GiB` free per GPU** (with a `77.9 GiB` prompt cache + resident Engram in host RAM)
- **Exactness:** **100% SHA-256 bit-exact match** across Hardware FP8 (`sm_103a`) == Software FP8 == Plain (`--no-drafts`) on every prompt (`code`, `chat`, `math`) plus repeat determinism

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

| Workload | Plain (`--no-drafts`) | `DFly2` (Same-Commit SW FP8) | **`DFly2` + Hardware FP8 (`-Dnative-fp-decode`, `sm_103a`)** | HW FP8 Gain | SHA-256 (16-hex, 100% Bit-Exact) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | 72.62 tok/s | 127.02 tok/s (`128.26`) | **147.54 tok/s** | **+16.2%** | `67ef9378f940bcde` (exact) |
| **C1 Chat** (RoCE v2 RDMA) | 72.68 tok/s | 117.67 tok/s (`118.25`) | **136.82 tok/s** | **+16.3%** | `f77bfe1aa763fe99` (exact + repeat) |
| **C1 Math** (`7^100 mod 13`) | 72.72 tok/s | 151.52 tok/s (`152.21`) | **175.46 tok/s** | **+15.8%** | `04d7352c0444ac8d` (exact) |
| **Prefill 1.7k** (`1,655` in + `32` out) | `0.608 s` wall | **`0.418 s` wall** | — | — | `2aa0afe38bb94d7f` (exact) |
| **C2 Concurrent** (2 × 256 tok) | 135.90 tok/s agg | 173.14 tok/s agg | **194.63 tok/s agg** (`98.2` med) | **+12.4%** | Exact |
| **C4 Concurrent** (4 × 256 tok) | 243.96 tok/s agg | 279.73 tok/s agg | **337.23 tok/s agg** (`89.7` med) | **+20.6%** | Exact |
| **C8 Concurrent** (8 × 256 tok) | 415.06 tok/s agg | 415.10 tok/s agg | **494.10 tok/s agg** (`64.5` med) | **+19.0%** | Exact |

See [gb300-speedups.md](gb300-speedups.md) for the same-commit A/B comparison across all GB300 models.

---

## Reproducible Launch Recipe

Build `tensorfold-native` for `sm_103a` with hardware FP8 decode (`nvcc 13.2+`):

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true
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
