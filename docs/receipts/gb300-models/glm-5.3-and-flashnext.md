# GLM-5.3 (`2× GB300 TP=2`), GLM-5.3-Flash (`1× GB300`) & Qwen3.8-Flash-Next (`1× GB300`) — Fleet v3.6 NVFP4 Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> All runs verified **5/5 SHA-256 bit-exact** (`D1 == D0 == DFlash2 == repeat`) on the unified `sm_103,120` Fleet v3.6 binary (`-Dnvcc=... -Dtp-nvcc=... -Dnative-fp-decode=true`) with **zero GB300 tuning overrides**.

---

## 1. Full `RadixArk/GLM-5.3-NVFP4` (`2× GB300 TP=2`, Dual-Rail RoCE v2)

Full flagship `GLM-5.3-NVFP4` (`hidden=6144`, `moe_intermediate=2048` → `1024`/rank, `256` routed experts, `215.06 GiB`/GPU) runs across **2× NVIDIA GB300 (`sm_103a`)** via `TF_GLM_TP_DIRECT=1` and dual-rail RoCE v2 RDMA writes (`-Dtp-nvcc`). Fleet v3.6's batched GLM glue/KDA/argmax + zero-SMEM `L2::256B` NVFP4 experts (`decode_reg_body` + sparse `runPromptPairs`) lift C1 by **`+14–21%`** (`+33%` Plain), C2 by **`+21.5%`**, C4 by **`+37.8%`**, and C8 by **`+16.1%`** over Fleet v2 — while preserving **5/5 SHA-256 `MTP == Plain`** parity (`50.1 s` load, timed windows `21.54 / 27.08 / 64.06 ms` at 1 / 4 / 32 rows).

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

| Mode | C1 Code | C1 Chat | C1 Math | C2 Agg | C4 Agg | C8 Agg | Prefill 2k | SHA-256 Parity (`MTP == D0 == repeat`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Fleet v3.6 MTP (`D1`)** | **`105.59`** (**+19.0%**) | **`108.14`** (**+20.7%**) | **`143.93`** (**+14.3%**) | **`157.48`** (`80.6` med, **+21.5%**) | **`201.23`** (`51.3` med, **+37.8%**) | **`240.62`** (`30.4` med, **+16.1%**) | **`0.881 s`** | **5/5 exact** (`d90d2a0db6deef25` / `4f5c932175a59d05` / `bdc77e67c469808e`) |
| **Fleet v3.6 Plain (`--no-drafts`)** | **`56.06`** (**+32.2%**) | **`56.24`** (**+32.4%**) | **`56.34`** (**+32.5%**) | — | `56.11` | `56.14` | `1.210 s` | **5/5 bit-exact** (repeat deterministic) |
| *Fleet v2 MTP (`D1`)* | *88.76* | *89.59* | *125.92* | *129.62* | *146.05* | *207.21* | — | *Baseline* |

---

## 2. `nvidia/GLM-5.3-Flash-NVFP4` (+ `incoai/GLM-5.3-Flash-DFlash2`, `1× GB300`)

Single-GPU serving (`--tp 1 --rank 0`, `hidden=4096`, `moe_intermediate=2048`, `288` routed experts, `184.24 GiB` VRAM, `~37 s` load) with auto-ON `TF_GLM_GRAPHS`, batched KDA/MLA/argmax, `.plain_streams=12`, and `v3.6` zero-SMEM `L2::256B` NVFP4 experts (`decode_reg_body` + sparse `runPromptPairs`; timed windows `8.36 / 11.20 / 26.28 ms` at 1 / 4 / 32 rows):

### Reproducible Launch Commands

```bash
# Built-in MTP (zero overrides — peak C16: 776.8 tok/s)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/GLM-5.3-Flash-NVFP4 \
  --tp 1 --rank 0 --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Lossless DFlash2 speculative drafter (peak C1: 369.5 tok/s math, 227.3 code, 761.5 C16)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/GLM-5.3-Flash-NVFP4 \
  --drafter /models/GLM-5.3-Flash-DFlash2 \
  --tp 1 --rank 0 --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Verified Results (`1× GB300`, Greedy `temperature=0`, `max_tokens=256`, Zero Overrides)

| Mode | C1 Code | C1 Chat | C1 Math | C2 Agg | C4 Agg | C8 Agg | **C16 Agg** | Prefill 2k | SHA-256 Parity (`DFlash2 == MTP == Plain`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Fleet v3.6 `DFlash2`** | **`227.31`** (**+11.8%**) | **`181.66`** (**+18.0%**) | **`369.49`** (**3.20×**, **+28.9%**) | **`286.78`** (**+26.5%**) | **`434.89`** (**+31.3%**) | **`599.29`** (**+43.0%**) | **`761.45`** (**+60.1%**) | `0.459 s` | **5/5 bit-exact** (`7c4d1e53d6d64cbe` / `5a1de7978a6436f7` / `10ad2eb1d0b6eea2` / `6143c5fa4f862afc`) |
| **Fleet v3.6 Built-In MTP** | **`193.34`** | **`174.46`** | **`283.18`** | **`293.30`** | **`432.70`** | **`595.20`** | **`776.80`** (**+84.0%** vs v2) | **`0.455 s`** | **5/5 bit-exact** |
| **Fleet v3.6 Plain (`--no-drafts`)** | `115.26` | `115.69` | `115.35` | — | — | — | **`747.60`** (**7.96×** vs v2) | `0.665 s` | **5/5 bit-exact** |
| *Fleet v2 `DFlash2` / MTP* | *203.35 / 175.72* | *154.00 / 149.68* | *286.56 / 210.33* | *226.76 / 217.86* | *331.33 / 298.53* | *419.10 / 364.72* | *475.59 / 422.29* | *0.507 s* | *v2 Baseline* |

---

## 3. `nvidia/Qwen3.8-Flash-Next-FP4-Local` (`1× GB300`)

NVIDIA's NVFP4 quantization of `Qwen3.8-Flash-Next` (`96 GiB`, `hidden=2560`, `moe_intermediate=640`, `512` experts top-`10`) runs natively on **1× GB300** with built-in MTP drafting and `sm_103a` Swap-AB NVFP4 experts (`v3.6` shape-gates `decode_reg_body` to `dims>=2048 && width>=1024` so narrow `width=640` checkpoints automatically retain the optimal `sm_103a` Swap-AB path with zero regression and **5/5 SHA-256 `D1 == D0 == repeat`** parity).

### Reproducible Launch Command

```bash
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen3.8-Flash-Next-FP4-Local \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Verified Results (`1× GB300`, Greedy `temperature=0`, `max_tokens=256`, Zero Overrides)

| Mode | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity (`D1 == D0 == repeat`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Built-In MTP (`D1`, v3.6 verified)** | **`307.95–318.61`** | **`249.60–252.30`** | **`342.34–346.95`** | **`662.01–680.18`** | **`964.51–969.04`** | **`1,209.86–1,267.35`** | **5/5 exact** (`1e500fd15ede7577` / `8b4bbff11b9aa131` / `429ee8c6e66dd358`) |
| **Plain (`--no-drafts`, v3.6)** | **`123.86`** | **`124.25`** | **`124.31`** | `355.10` | `535.68` | `681.99–709.80` | **5/5 bit-exact** (repeat deterministic) |

---

## 4. Compatibility Notes on Other Newly Checked Frontier Checkpoints (Dec 2026)

| Checkpoint | Footprint | Status on `ronanlabs/gb300-fleet-v3` |
| :--- | ---: | :--- |
| `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` | `106 GiB` / `57 GiB` | **LIVE on `1× GB300`!** See [qwen4-35b-a3b-gb300.md](qwen4-35b-a3b-gb300.md) (`1,975 tok/s` FP8 C16, `17.3k` 16k prefill, `1,562–1,579 tok/s` BF16 C16). |
| `Qwen/Qwen3.8-Flash-Next-FP8` | `173 GiB` | FP8 layout refusal — use `nvidia/Qwen3.8-Flash-Next-FP4-Local` above. |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | `328.1 GiB` | Exceeds single-GB300 HBM3e (`249.1 GiB`); `nemotron` CUDA backend is single-GPU only. |
| `openai/gpt-oss-120b` | `~65 GiB` | No native CUDA family backend in `tensorfold-native` yet (`experts_mxfp4.cu` kernel support is ready). |
