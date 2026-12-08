# Tencent Hy4-flash-FP8 (`267.4 GiB`, 1M Context + Built-In `DFly2` + Engram) — 2× NVIDIA GB300 (`TP=2`, Dual-Rail RoCE v2)

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.

---

## Summary (Updated to Fleet v3.6)

Combining Fleet v3.6's shared `sm_103a` FP8 MoE rewrites (**down-only `PF=4` zero-SMEM `L2::256B` decode** + **zero-spill `CW=4` shared-X FP8 prefill**), `sm_103a` `qmmf`/`prompt16` hardware FP8 decode (`cvt.rn.bf16x2.e4m3x2`), and the embedded RoCE v2 TP mailbox kernel (`-Dtp-nvcc`) pushes **Tencent `Hy4-flash-FP8`** (`267.4 GiB`, 512 routed LatentMoE experts, 1M context window, built-in 5-layer `DFly2` speculative decoding, and host-resident Engram tables) to new all-time records across **2× NVIDIA GB300 (`sm_103a`)**:

- **Single-stream with built-in 5-layer `DFly2` (Fleet v3.6, zero overrides):**
  - **C1 Math:** **`213.05 tok/s`** (**`+2.2%`** over Fleet v2 `208.56`, **`+40.6%`** over SW FP8 `151.52`, **`5.30×`** vs upstream `2× GB10`)
  - **C1 Chat:** **`165.51 tok/s`** (**`+3.9%`** over Fleet v2 `159.36`, **`+40.7%`** over SW FP8 `117.67`)
  - **C1 Code:** **`178.14 tok/s`** (**`+40.2%`** over SW FP8 `127.02`)
  - **Prefill 2k (`1,655` prompt + `32` reply):** **`0.338 s`** (`DFly2`) / `0.492 s` (Plain)
- **Concurrent throughput (`2× GB300 TP=2`, Fleet v3.6):**
  - **`DFly2` C2:** **`240.37 tok/s` aggregate** (`122.14` med/stream, **`+2.7%`** over Fleet v2 `233.97`, **`+38.8%`** over SW FP8)
  - **`DFly2` C4:** **`395.04 tok/s` aggregate** (`99.5` med/stream, **`+41.2%`** over SW FP8)
  - **`DFly2` C8:** **`576.19 tok/s` aggregate** (`75.09` med/stream, **`+3.7%`** over Fleet v2 `555.40`, **`+38.8%`** over SW FP8)
  - **Plain (`--no-drafts`) C1 / C4 / C8:** **`99.48` C1** (**`+3.0%`** vs v2), **`336.63` C4** (**`+4.0%`** vs v2), **`586.70 tok/s` C8** (**`+3.2%`** vs v2 `568.74`, **`+41.4%`** over SW FP8!)
- **Memory per GB300:** **`80.10 GiB` model (`88.4 GiB` VRAM)** — leaving **`160.3 GiB` free per GPU** (with resident Engram in host RAM, `~60 s` load)
- **Exactness:** **100% SHA-256 bit-exact match** across Fleet v3.6 (`DFly2`) == Fleet v3.6 Plain (`--no-drafts`) == Fleet v2 == Initial HW FP8 == Software FP8 on every prompt (`code`, `chat`, `math`) plus repeat determinism.

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPUs | `2× NVIDIA GB300` (`sm_103a`, `256,703 MiB` HBM3e each), 1 per DGX Station |
| Interconnect | Dual-rail RoCE v2 RDMA (`NCCL 2.32.3`, `TF_TP_ROCE_FAST=1`, `TF_TP_MAILBOX_MAX_KB=1024`, `-Dtp-nvcc` mailbox kernel) |
| Driver / CUDA | NVIDIA `595.99.02` / CUDA `13.2` |
| Checkpoint | `tencent/Hy4-flash-FP8` (`148` shards, `267.4 GiB`, full W8A16 precision `--precision full`) |
| Engram & KV | `TF_HY4_ENGRAM_MODE=resident` (host RAM), `TF_HY4_SHARD_REP=1`, paged `bf16` KV |
| Context / Parallel | `--context 32768 --parallel 8` (loaded in `~60 s`, zero kernel overrides) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`, Unified `sm_103,120` `-Dtp-nvcc`)

| Workload | SW FP8 (`DFly2`) | Fleet v2 (`DFly2`) | **Fleet v3.6 (`DFly2`)** | **Fleet v3.6 Plain (`--no-drafts`)** | Gain vs SW FP8 | SHA-256 (16-hex, 100% Bit-Exact) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | `127.02 tok/s` | `179.41 tok/s` | **`178.14 tok/s`** | **`99.17 tok/s`** | **`+40.2%`** | `67ef9378f940bcde` (exact) |
| **C1 Chat** (RoCE v2 RDMA) | `117.67 tok/s` | `159.36 tok/s` | **`165.51 tok/s`** (**+3.9%**) | **`99.48 tok/s`** | **`+40.7%`** | `f77bfe1aa763fe99` (exact + repeat) |
| **C1 Math** (`7^100 mod 13`) | `151.52 tok/s` | `208.56 tok/s` | **`213.05 tok/s`** (**+2.2%**) | **`99.48 tok/s`** | **`+40.6%`** | `04d7352c0444ac8d` (exact) |
| **Prefill 2k** (`1,655` in + `32` out) | — | — | **`0.338 s`** | `0.492 s` | — | Exact |
| **C2 Concurrent** (2 × 256 tok) | `173.14 tok/s` | `233.97 tok/s` | **`240.37 tok/s`** (`122.1` med, **+2.7%**) | — | **`+38.8%`** | Exact |
| **C4 Concurrent** (4 × 256 tok) | `279.73 tok/s` | `392.18 tok/s` | **`395.04 tok/s`** (`99.5` med) | **`336.63 tok/s`** (**+4.0%**) | **`+41.2%`** | Exact |
| **C8 Concurrent** (8 × 256 tok) | `415.10 tok/s` | `555.40 tok/s` | **`576.19 tok/s`** (`75.1` med, **+3.7%**) | **`586.70 tok/s`** (**+3.2%**) | **`+38.8%`** (**`+41.4%`** plain!) | Exact |

See [gb300-fleet-v36.md](gb300-fleet-v36.md) for the full Fleet v3.6 kernel architecture and multi-family ablation receipts.

---

## Reproducible Launch Recipe

Build `tensorfold-native` for `sm_103a` with hardware FP8/FP4 decode **and `-Dtp-nvcc`** for the fast RoCE TP mailbox kernel (`nvcc 13.2+`):

```bash
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast
```

Stage a shared 32-byte rank secret (`chmod 600 /path/to/rank.key`) on both hosts, then launch rank 1 and rank 0 (all Fleet v3.6 `sm_103a` FP8 kernels are auto-enabled with zero overrides; opt out via `TF_FP8_PF4=0 TF_FP8_PROMPT_CW4=0 TF_SM103_EXPERTS=0 TF_SM103_QMMF=0`):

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

Add `--no-drafts` on both ranks for peak C8 batch throughput (**`586.7 tok/s`**) or to verify bit-exact parity against plain decoding.
