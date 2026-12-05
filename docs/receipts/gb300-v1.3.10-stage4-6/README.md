# NVIDIA DGX Station GB300 — Stages 4, 5, 6 & Model Expansion Verified Receipts

**Hardware (2× NVIDIA DGX Station GB300 linked via Dual-Rail 800 Gb/s RoCE v2):**
- **Primary tier (2×):** NVIDIA GB300 (`sm_103`, `250.7 GiB` HBM3e each = **`501.4 GiB`** HBM3e, 8 TB/s/GPU)
- **Secondary tier (2×):** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, `95.6 GiB` GDDR7 each = **`191.2 GiB`** GDDR7)
- **Total cluster GPU VRAM:** **`692.6 GiB`** pure GPU VRAM across 4 GPUs on two desktop workstations
- **Interconnect:** Dual-rail ConnectX-8 RoCE v2 (`mlx5_0,mlx5_1`, 2 stripes/peer, RDMA writes up to 4096 KiB, NCCL 2.30.7 `NET/IB`)
- **Software:** TensorFold (`v1.3.10` base, Ash Hart, Apache-2.0) cross-compiled `aarch64-linux-gnu` with `-Dsm=103,120 -Dnative-fp-decode=true`
- **Historical note:** *To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).*

---

## 1. Full 744B GLM-5.3 Progression Ladder (Stages 3a → 3b → 3c → 4 → 6A)

All runs use identical greedy (`temperature=0.0`, `--no-thinking`) canonical prompts (`code`, `chat`, `prefill2k` = `3,440` prompt tokens, `256` output tokens).

| Stage | Topology & Placement | Checkpoint | Context | Code C1 (tok/s) | Chat C1 (tok/s) | Prefill2k (pf → dec) | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity Group |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **3a** | 1× GB300 + Grace C2C tail spill (19 layers) | GLM-5.3 EXL3 2.75bpw (`272.7 GiB`) | 8K / 32K | 24.80 | 21.60 | — | — | — | — | **Group A** (`9bba153d...`) |
| **3b** | 1× GB300 + `TFEXP001` hot/cold C2C spill | GLM-5.3 EXL3 2.75bpw (`272.7 GiB`) | 8K / 32K | 33.90 | 27.30 | 1,019 → 24.5 | — | — | — | **Group A** (100% exact vs 3a) |
| **3c** | 1× GB300 + 1× RTX PRO 6000 (isolated `/dev/shm` tail58) | GLM-5.3 EXL3 2.75bpw (`272.7 GiB`) | 64K | 36.28 | 28.46 | 947.5 → 26.66 | 30.05 | 31.03 | — | **Group A** (100% exact vs 3a/3b) |
| **4.1** | **2× GB300** Dual-Rail RoCE `TP=2` (`TF_GLM_TP_DIRECT=1`) | GLM-5.3 EXL3 2.75bpw (`272.7 GiB`) | **64K** (`16` streams) | **75.62** | **62.38** | **2,028.6 → 73.98** | **142.85** | **198.19** | **239.50** | **Group B** (`b7bad424...`) |
| **6A.2** | **ALL 4 GPUs** (`2× GB300 + 2× RTX 6000`, tail58) | GLM-5.3 EXL3 2.75bpw (`272.7 GiB`) | **128K** (`125 GiB` free/GB300) | **72.79** | **60.12** | **1,770.0 → 71.49** | 65.41 | — | — | **Group B (100% exact vs 4.1!)** |
| **4.2** | **2× GB300** Dual-Rail RoCE `TP=2` (`TF_GLM_TP_DIRECT=1`) | **RadixArk GLM-5.3 NVFP4 (`432.9 GiB`)** | **32K** (`8` streams) | **72.08** | **68.39** | **2,113.7 → 73.92** | **151.03** | **208.51** | — | **Group C** (`2a4a028e...`) |
| **6A.1** | **ALL 4 GPUs** (`2× GB300 + 2× RTX 6000`, tail58) | **RadixArk GLM-5.3 NVFP4 (`432.9 GiB`)** | **128K** (`71.5 GiB` free/GB300) | **69.71** | **65.99** | **1,851.3 → 71.09** | 67.18 | — | — | **Group C (100% exact vs 4.2!)** |

**Key highlights:**
- **Stage 4.1 vs Stage 3c:** `2.08×` C1 code (`75.62` vs `36.28`), `2.19×` C1 chat (`62.38` vs `28.46`), `2.78×` prefill2k decode (`73.98` vs `26.66`), **`4.75×` C4** (`142.85`), and **`6.39×` C8** (`198.19`, scaling to `239.50 tok/s` at C16).
- **Stage 4.2 (`RadixArk/GLM-5.3-NVFP4`, `432.94 GiB`):** Unlocked by adding `modelopt-nvfp4`/`modelopt-mixed` admission to `glm_moe_dsa` and BF16 dense-layer MLP support (`layers 0..2`) for ModelOpt NVFP4 checkpoints. Achieves lower TTFT (`120 ms` vs `162 ms`), faster C1 chat (`68.39` vs `62.38`), and higher C4/C8 throughput (`151.03` / `208.51 tok/s`) than EXL3 2.75bpw.
- **Stage 6A (`ALL 4 GPUs`, `692.6 GiB` VRAM):** Extending the CDMM-safe isolated `--glm-tail-worker` to `TP>=2` via `ncclBroadcast` of the tail worker's `ncclUniqueId` over the parent communicator retains **`96.2%–96.7%` of `2× GB300` C1 throughput** without CUDA graphs, frees `71.5–125.0 GiB` HBM per GB300 to unlock **128K context**, and achieves **100.0% SHA-256 bit-exact parity** across `sm_103 + sm_120` on BOTH Full 744B NVFP4 (`2a4a028e457f00f4`, `2f45297350b48939`, `5012ae221cc70e18`) and Full 744B EXL3 (`b7bad42493bbf346`, `f1f74336a2d204dd`, `bcfe62b985ccfde8`).

---

## 2. Stage 5 — `sm_103` Blackwell Ultra Empirical A/B Kernel Audit

| Kernel Path | Change Tested on `sm_103` | SHA-256 Parity | Live A/B Throughput Result | Decision |
|---|---|---|---|---|
| `exl3_experts.cu` / `exl3_grouped.cuh` (`tf_exl3::AHEAD`) | Enable `sm_120` software-pipelined tile prefetch on `sm_103` | 100% exact (`228ae6ce...` / `1999ee5c...`) | **Regressed `-3.0%` to `-5.7%`**: C1 code `126.77 → 121.55` (`-4.1%`), C1 chat `121.56 → 117.90` (`-3.0%`), C4 `260.06 → 245.27` (`-5.7%`), C8 `361.38 → 346.18` (`-4.2%`). Reverting to `PLAIN` recovered **`128.44` code / `125.03` chat**. | **REVERTED on `sm_103`** (`sm_120+` keeps `AHEAD`; GB300 8 TB/s HBM3e loses occupancy to register pressure) |
| `qwen3_5/cuda_mt2.zig` (`w2`) | Enable wide-2 attention on `sm_103` | 100% exact (`132b2244...`, `67b2eba7...` at 25K ctx) | Parity on short (`76.38` vs `76.36`) and 25K ctx (`69.11` vs `68.98`, `5,702 tok/s` prefill) | **KEPT** |
| `hy4_flash` CTA clusters | Enable CTA clusters on `sm_103` | — | Enabled for Blackwell Ultra cluster support | **KEPT** |
| `glm_moe_dsa` ModelOpt NVFP4 + BF16 dense MLPs | Admit `modelopt-nvfp4` / `modelopt-mixed` and read BF16 dense MLPs (`layers 0..2`) | 100% exact across 2× GB300 and 4-GPU | Unlocked **Full 744B `RadixArk/GLM-5.3-NVFP4`** (`72.08` C1 / `208.51` C8) | **KEPT** |

---

## 3. Stage 6B — All 4 GPUs Dual-Tier Simultaneous Serving (`40 Concurrent Streams`)

Running all 4 GPUs simultaneously across both workstations (`668.5 GiB` active resident VRAM):
- **Tier 1 (`2× GB300`, Dual-Rail RoCE `TP=2`, `247.8 GiB/GPU`):** Full 744B `RadixArk/GLM-5.3-NVFP4` (`C8` concurrent) → **`208.66 tok/s`** sustained decode (**`0.0%` interference** vs solo `208.51 tok/s`!)
- **Tier 2 (`2× RTX PRO 6000`, `DP=2`, `86.4 GiB/GPU`):** 2× `Nemotron-3.5-Super-VL-120B-NVFP4` (`C16 + C16` concurrent) → **`809.76` + `1,149.81 tok/s`** sustained decode
- **Combined 4-GPU sustained cluster decode:** **`2,168.23 tok/s`** (`10,240` completion tokens in `11.2 s` wall across 40 simultaneous streams!)

---

## 4. Comprehensive Model Expansion Matrix (Single-GPU, Cross-SM, & Dual-Station)

| Model | Quant / Size | Hardware | C1 Code (tok/s) | C1 Chat (tok/s) | C4 Agg | C8 Agg | C16 Agg | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Nemotron-3.5-Lightning-30B-A3B** | NVFP4 | 1× GB300 | **618.48** | **567.00** | **1,416.55** | **1,917.73** | **2,282.35** | TTFT `20.6 ms` |
| **Qwen3.8-Flash-Next** | FP4-Local | 1× GB300 | **280.78** | **242.84** | **802.76** | **1,305.90** | **1,547.56** | TTFT `33.5 ms` |
| **Nemotron-3.5-Super-VL-120B-A12B** | NVFP4 (`70 GiB`) | 1× GB300 | **321.44** | **286.24** | **565.14** | **989.56** | **1,055.70** | TTFT `43.3 ms`; **100% SHA-256 exact** vs RTX 6000! |
| **Nemotron-3.5-Super-VL-120B-A12B** | NVFP4 (`70 GiB`) | 1× RTX PRO 6000 | 240.36 | 218.27 | 422.02 | 704.35 | 772.12 | GB300 is **`1.31–1.40×`** faster |
| **Qwen3.8-27B + DFlash2** | NVFP4 (`21 GiB`) | 1× GB300 | **343.74** | **299.74** | **657.58** | **865.97** | **940.97** | **`4.49×` C1 speedup** vs base; **100% SHA-256 exact**! |
| **Qwen3.8-27B (Base)** | NVFP4 (`21 GiB`) | 1× GB300 | 76.51 | 78.03 | 275.11 | 493.09 | 830.34 | **100% SHA-256 exact** vs RTX 6000! |
| **Qwen3.8-27B (Base)** | NVFP4 (`21 GiB`) | 1× RTX PRO 6000 | 58.58 | 59.27 | 211.89 | 390.92 | 699.76 | GB300 is **`1.31×`** faster |
| **GLM-5.3-Flash + DFlash2** | NVFP4 (`191 GiB`) | **2× GB300 RoCE `TP=2`** | **201.15** | **172.14** | **400.18** | **607.60** | **715.54** | `5,918.7 tok/s` prefill2k; `67.9 GiB` prompt cache/GPU |
| **GLM-5.3-Flash + DFlash2** | NVFP4 (`191 GiB`) | 1× GB300 | 158.97 | 134.61 | 308.87 | 466.80 | — | Base 1× GB300: `136.34` / `112.68` (`+16.6%` / `+19.4%`) |
| **GLM-5.3-Flash + DFlash2** | EXL3 4bpw (`164 GiB`) | **2× GB300 RoCE `TP=2`** | **187.55** | **173.57** | **400.94** | **596.50** | **707.09** | `5,848.0 tok/s` prefill2k; `71.9 GiB` prompt cache/GPU |
| **GLM-5.3-Flash + DFlash2** | EXL3 4bpw (`164 GiB`) | 1× GB300 | 156.92 | 128.09 | 299.24 | 445.14 | — | Base 1× GB300: `128.44` / `125.03` |
| **Simultaneous 1-Station Dual-GPU** | Flash+DFlash2 + Nemotron-120B | 1× GB300 + 1× RTX 6000 | — | — | — | **920.53** (C8+C8) | — | Zero contention across GB300 + RTX PRO 6000 |

---

## 5. Reproducible Launch Commands (Privacy-Scrubbed)

### Stage 4 (`2× GB300`, Dual-Rail RoCE `TP=2` — Full 744B GLM-5.3 EXL3 or NVFP4)
```bash
# On both nodes (rank 0 on <MASTER_ROCE_IP>, rank 1 on peer; identical 32-byte key in /path/to/rank.key):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
NCCL_COMM_ID=<MASTER_ROCE_IP>:29500 NCCL_SOCKET_IFNAME=<ROCE_IF0> \
NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 \
TF_ROCE_HCA=mlx5_0,mlx5_1 TF_ROCE_GID_INDEX=3 \
TF_RANK_SECRET_FILE=/path/to/rank.key TF_GLM_TP_DIRECT=1 \
./tensorfold-native serve /models/hf/RadixArk__GLM-5.3-NVFP4 \
  --tp 2 --rank <0|1> --device 0 --port 18090 --context 32768 --parallel 8 --no-thinking
```

### Stage 6A (`ALL 4 GPUs`: `2× GB300 + 2× RTX PRO 6000`, `128K` Context)
```bash
# Same base env as Stage 4, adding CDMM-isolated tail worker across both RTX PRO 6000s:
TF_GLM_TP_DIRECT=1 TF_KV_PAGES=off TF_GLM_TAIL_DEVICE=0 TF_GLM_TAIL_FROM=58 \
./tensorfold-native serve /models/hf/RadixArk__GLM-5.3-NVFP4 \
  --tp 2 --rank <0|1> --device 0 --port 18090 --context 131072 --parallel 4 --prompt-cache-gib 0 --no-thinking
```

---

## 6. Next Frontier Target: Amazon Ergo 1.1T (`Amazon-FMR/Ergo`)

`Amazon-FMR/Ergo` (1.1T total / 55B active MoE, 64 layers, 256 routed top-8 + 1 shared, 3:1 sliding-window-512 RoPE / global NoPE, 1M context, native MXFP4 `~583 GiB`) exceeds `2× GB300` (`501.4 GiB`) by `~82 GiB`, **making Stage 6A (`2× GB300 + 2× RTX PRO 6000 = 692.6 GiB` VRAM) the exact desktop topology required to hold Ergo 1.1T 100% resident in GPU VRAM** (`48` layers `~219 GiB/GB300` + `16` layers `~72.5 GiB/RTX PRO 6000`, leaving `~106 GiB` combined KV headroom for long-context global layers).

---

*Built on [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Ash Hart, Apache-2.0). Stage 3b hot/cold router-calibrated placement inspired by James & Milo (`al-engr.com`).*
