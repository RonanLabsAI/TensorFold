# Tencent Hy4-flash-FP8 (`267.4 GiB`, 1M Context + Built-In `DFly2` + Engram) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.

---

## Summary

Enabling `sm_103a` Swap-AB FP8 MoE experts (`fp8_experts.cu`), `sm_103a` `qmmf`/`prompt16` hardware FP8 decode (`cvt.rn.bf16x2.e4m3x2`), and `sm_103` admission in `hy4_flash` unlocks **Tencent `Hy4-flash-FP8`** (`267.4 GiB`, 512 routed LatentMoE experts, 1M context window, built-in 5-layer `DFly2` speculative decoding, and host-resident Engram tables) across **2× NVIDIA GB300 (`sm_103a`)** linked over dual-rail RoCE v2 (`TF_TP_ROCE_FAST=1`):

- **Single-stream with built-in 5-layer `DFly2` + Fleet v2 `sm_103a` Swap-AB FP8:**
  - **C1 Math:** **`208.56 tok/s`** (**`+18.9%`** over initial HW FP8 `175.46`, **`+37.6%`** over SW FP8 `151.52`, **`5.19×`** vs upstream `2× GB10`)
  - **C1 Code:** **`179.41 tok/s`** (**`+21.6%`** over initial HW FP8 `147.54`, **`+41.2%`** over SW FP8 `127.02`)
  - **C1 Chat:** **`159.36 tok/s`** (**`+16.5%`** over initial HW FP8 `136.82`, **`+35.4%`** over SW FP8 `117.67`)
- **Concurrent throughput (`2× GB300 TP=2`):**
  - **`DFly2` C2:** **`233.97 tok/s` aggregate** (`118.89` med/stream, **`+20.2%`** over `194.63`)
  - **`DFly2` C4:** **`392.18 tok/s` aggregate** (`104.27` med/stream, **`+16.3%`** over `337.23`, **`+40.2%`** over SW FP8)
  - **`DFly2` C8:** **`555.40 tok/s` aggregate** (`73.89` med/stream, **`+12.4%`** over `494.10`, **`+33.8%`** over SW FP8)
  - **Plain (`--no-drafts`) C1 / C4 / C8:** **`96.62` C1** (**`+32.9%`** over `72.72`), **`323.64` C4** (**`+32.7%`**), **`568.74 tok/s` C8** (**`+37.0%`** over `415.06`!)
- **Memory per GB300:** **`80.10 GiB` model (`88.4 GiB` VRAM)** — leaving **`160.3 GiB` free per GPU** (with resident Engram in host RAM)
- **Exactness:** **100% SHA-256 bit-exact match** across Fleet v2 Swap-AB FP8 (`DFly2`) == Fleet v2 Plain (`--no-drafts`) == Initial HW FP8 == Software FP8 on every prompt (`code`, `chat`, `math`) plus repeat determinism

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPUs | `2× NVIDIA GB300` (`sm_103a`, `256,703 MiB` HBM3e each), 1 per DGX Station |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.32.3`, `TF_TP_ROCE_FAST=1`, `TF_TP_MAILBOX_MAX_KB=1024`) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA `13.2` |
| Checkpoint | `tencent/Hy4-flash-FP8` (`148` shards, `267.4 GiB`, full W8A16 precision `--precision full`) |
| Engram & KV | `TF_HY4_ENGRAM_MODE=resident` (host RAM), `TF_HY4_SHARD_REP=1`, paged `bf16` KV |
| Context / Parallel | `--context 32768 --parallel 8` (loaded in `~63 s`, zero kernel overrides) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`)

| Workload | SW FP8 (`DFly2`) | Initial HW FP8 (`DFly2`) | **Fleet v2 `sm_103a` Swap-AB (`DFly2`)** | **Fleet v2 Plain (`--no-drafts`)** | Gain vs SW FP8 | SHA-256 (16-hex, 100% Bit-Exact) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | `127.02 tok/s` | `147.54 tok/s` | **`179.41 tok/s`** | `96.33 tok/s` | **`+41.2%`** (`+21.6%` vs HW v1) | `67ef9378f940bcde` (exact) |
| **C1 Chat** (RoCE v2 RDMA) | `117.67 tok/s` | `136.82 tok/s` | **`159.36 tok/s`** | `96.62 tok/s` | **`+35.4%`** (`+16.5%` vs HW v1) | `f77bfe1aa763fe99` (exact + repeat) |
| **C1 Math** (`7^100 mod 13`) | `151.52 tok/s` | `175.46 tok/s` | **`208.56 tok/s`** | `96.62 tok/s` | **`+37.6%`** (`+18.9%` vs HW v1) | `04d7352c0444ac8d` (exact) |
| **C2 Concurrent** (2 × 256 tok) | `173.14 tok/s` | `194.63 tok/s` | **`233.97 tok/s`** (`118.9` med) | — | **`+35.1%`** (`+20.2%` vs HW v1) | Exact |
| **C4 Concurrent** (4 × 256 tok) | `279.73 tok/s` | `337.23 tok/s` | **`392.18 tok/s`** (`104.3` med) | `323.64 tok/s` | **`+40.2%`** (`+16.3%` vs HW v1) | Exact |
| **C8 Concurrent** (8 × 256 tok) | `415.10 tok/s` | `494.10 tok/s` | **`555.40 tok/s`** (`73.9` med) | **`568.74 tok/s`** | **`+33.8%`** (`+37.0%` plain!) | Exact |

See [gb300-speedups.md](gb300-speedups.md) for the full Fleet v2 A/B breakdown across all GB300 models.

---

## Reproducible Launch Recipe

Build `tensorfold-native` for `sm_103a` with hardware FP8/FP4 decode (`nvcc 13.2+`):

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast
```

Stage a shared 32-byte rank secret (`chmod 600 /path/to/rank.key`) on both hosts, then launch rank 1 and rank 0 (all `sm_103a` Swap-AB FP8 kernels are auto-enabled with zero overrides; opt out via `TF_SM103_EXPERTS=0 TF_SM103_QMMF=0`):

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

Add `--no-drafts` on both ranks for highest C8 batch throughput (`568.7 tok/s`) or to verify bit-exact parity against plain decoding.
