# GLM-5.3 (`2× GB300 TP=2`), GLM-5.3-Flash (`1× GB300`) & Qwen3.8-Flash-Next (`1× GB300`) — NVFP4 Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> All runs verified **100% SHA-256 bit-exact** (`D1 == D0 == DFlash2 == repeat`) with Fleet v2's auto-ON `sm_103a` Swap-AB NVFP4 kernels (`experts_waves.zig` → `sm103`), `qmmf`/`prompt16`, and auto-ON `TF_GLM_GRAPHS` (**zero GB300 tuning overrides**).

---

## 1. Full `RadixArk/GLM-5.3-NVFP4` (`2× GB300 TP=2`, Dual-Rail RoCE v2)

Full flagship `GLM-5.3-NVFP4` runs cleanly across **2× NVIDIA GB300 (`sm_103a`)** via `TF_GLM_TP_DIRECT=1` (direct 2-rank sharding) with `215.06 GiB` model VRAM per GPU, `23.96 GiB` paged BF16 KV (`8` concurrent streams at `32,768` context), `4.9 GiB` prompt cache, and **`51.8 s`** load time (`TF_GLM_GRAPHS` auto-enabled on `sm_103`).

### Reproducible 2-Node Launch Recipe

**Node 1 (Rank 1):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TF_GLM_TP_DIRECT=1 TENSORFOLD_MEMORY_RESERVE_GIB=4 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/RadixArk__GLM-5.3-NVFP4 \
  --tp 2 --rank 1 --master <RANK0_RDMA_IP> --master-port 29561 \
  --context 32768 --parallel 8
```

**Node 0 (Rank 0 API Server):**

```bash
CUDA_VISIBLE_DEVICES=1 \
TF_RANK_SECRET_FILE=/path/to/rank.key \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
TF_GLM_TP_DIRECT=1 TENSORFOLD_MEMORY_RESERVE_GIB=4 \
NCCL_SOCKET_IFNAME=<RDMA_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
tensorfold-native serve /path/to/RadixArk__GLM-5.3-NVFP4 \
  --tp 2 --rank 0 --master <RANK0_RDMA_IP> --master-port 29561 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 8
```

### Verified Results (`2× GB300 TP=2`, Greedy `temperature=0`, `max_tokens=256`)

| Mode | C1 Code | C1 Chat | C1 Math | C2 Agg | C4 Agg | C8 Agg | SHA-256 Parity (`MTP == D0 == repeat`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Built-In MTP (`D1`)** | **`88.76`** (`2.09×`) | **`89.59`** (`2.11×`) | **`125.92`** (`2.96×`) | **`129.62`** (`65.1` med) | **`146.05`** (`37.5` med) | **`207.21`** (`26.4` med) | `57519bc8fe12360b` / `7562e89f769c2596` / `ef479548d698feb7` |
| **Plain (`--no-drafts`)** | `42.40` | `42.49` | `42.52` | — | `42.46` | — | **100% bit-exact** (repeat deterministic) |

---

## 2. `nvidia/GLM-5.3-Flash-NVFP4` (+ `incoai/GLM-5.3-Flash-DFlash2`, `1× GB300`)

Single-GPU serving (`--tp 1 --rank 0`) with auto-ON `TF_GLM_GRAPHS` and `sm_103a` Swap-AB NVFP4 experts (`~39–40 s` load):

### Reproducible Launch Commands

```bash
# Built-in MTP (zero overrides)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/GLM-5.3-Flash-NVFP4 \
  --tp 1 --rank 0 --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Lossless DFlash2 speculative drafter (peak C1: 286.6 tok/s math, 203.4 tok/s code, 475.6 C16)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/GLM-5.3-Flash-NVFP4 \
  --drafter /models/GLM-5.3-Flash-DFlash2 \
  --tp 1 --rank 0 --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Verified Results (`1× GB300`, Greedy `temperature=0`, `max_tokens=256`)

| Mode | C1 Code | C1 Chat | C1 Math | C2 Agg | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity (`DFlash2 == MTP == D0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`DFlash2` Drafter** | **`203.35`** | **`154.00`** | **`286.56`** (**3.04×**) | **`226.76`** | **`331.33`** | **`419.10`** | **`475.59`** | `2281efe41aad2680` / `e4f0ca17b203d3a2` / `2caff68fa51f4414` |
| **Built-In MTP (`D1`)** | `175.72` | `149.68` | `210.33` | `217.86` | `298.53` | `364.72` | `422.29` | **100% bit-exact** |
| **Plain (`--no-drafts`)** | `93.81` | `94.11` | `94.19` | `93.95` | `93.75` | `93.88` | `93.86` | **100% bit-exact** |

*(Note: For maximum `GLM-5.3-Flash` MTP C16 throughput [`553.4 tok/s` D1 / `444.5 tok/s` batched D0] with parallel BF16/KDA kernels, see `docs/receipts/gb300-fleet-turbo/README.md` on `ronanlabs/gb300-fleet-turbo`.)*

---

## 3. `nvidia/Qwen3.8-Flash-Next-FP4-Local` (`1× GB300`, NEW)

NVIDIA's NVFP4 quantization of `Qwen3.8-Flash-Next` (`96 GiB`) runs natively on **1× GB300** with built-in MTP drafting and `sm_103a` Swap-AB NVFP4 experts (`experts_waves.zig` → `sm103`), delivering **`346.95 tok/s` C1 math** and **`1,267.35 tok/s` C16 aggregate** with **100% SHA-256 `D1 == D0 == repeat` bit-exact parity**.

### Reproducible Launch Command

```bash
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen3.8-Flash-Next-FP4-Local \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Verified Results (`1× GB300`, Greedy `temperature=0`, `max_tokens=256`, Zero Overrides)

| Mode | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity (`D1 == D0 == repeat`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Built-In MTP (`D1`)** | **`318.61`** (`2.68×`) | **`252.30`** (`2.12×`) | **`346.95`** (`2.91×`) | **`680.18`** | **`969.04`** | **`1,267.35`** | `1e500fd15ede7577` / `8b4bbff11b9aa131` / `429ee8c6e66dd358` |
| **Plain (`--no-drafts`)** | `118.87` | `119.09` | `119.22` | `356.77` | `536.68` | `709.80` | **100% bit-exact** (repeat deterministic) |

---

## 4. Compatibility Notes on Other Newly Checked Frontier Checkpoints (Dec 2026)

During our Fleet v2 bring-up audit, we also tested several newly released / cached checkpoints against current `tensorfold-native`:

| Checkpoint | Footprint | Current Status on `ronanlabs/gb300-fleet-v2` |
| :--- | ---: | :--- |
| `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` (Dec 4, 2026) | `106 GiB` / `57 GiB` | **NOW LIVE natively on `1× GB300`!** See [qwen4-35b-a3b-gb300.md](qwen4-35b-a3b-gb300.md) (`178.7–190.0 tok/s` C1, `890–901 tok/s` C16). |
| `Qwen/Qwen3.8-Flash-Next-FP8` | `173 GiB` | Same FP8 layout refusal — use `nvidia/Qwen3.8-Flash-Next-FP4-Local` above. |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | `328.1 GiB` | Exceeds single-GB300 HBM3e (`249.1 GiB`); `nemotron` CUDA backend is single-GPU only (needs TP=2 or Grace cold-expert split). |
| `openai/gpt-oss-120b` | `~65 GiB` | No native CUDA family backend in `tensorfold-native` yet (`experts_mxfp4.cu` kernel support is ready and unit-verified `+9.7%`). |
