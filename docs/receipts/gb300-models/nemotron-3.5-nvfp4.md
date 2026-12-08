# NVIDIA Nemotron-3.5 Family (`Super-VL-120B`, `Bolt-74B`, `Lightning-30B` NVFP4) on GB300 (`sm_103a`)

Reproducible serving recipes and verified Fleet v2 (`sm_103a`) receipts for NVIDIA's Nemotron-3.5 NVFP4 models on [TensorFold](https://github.com/RonanLabsAI/TensorFold) (`sm_103a` + `sm_120`, Apache-2.0):

1. [`nvidia/Nemotron-3.5-Super-VL-120B-A12B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Super-VL-120B-A12B-NVFP4) (120B-A12B hybrid Mamba-Transformer LatentMoE with vision tower & built-in MTP)
2. [`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) (74B-A9B compact MoE with built-in MTP)
3. [`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) (30B-A3B classic 128-expert MoE + Affine4 MTP)

All Fleet v2 optimizations (`sm_103a` Swap-AB NVFP4 experts + split-K shared expert + `qmmf`/`prompt16`, `MAXSEG=16` Mamba/Attention, repeat-gated 8-slot shared CUDA Graph LRU, `float4` latent glue, batched zero-depth MTP absorbs, and 16-stream GB300 D0 batching) are **auto-enabled by default with zero environment overrides**.

## Reproducible Launch Commands

```bash
# Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (with vision tower)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16 --vision

# Nemotron-3.5-Bolt-74B-A9B-24GB
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Nemotron-3.5-Lightning-30B-A3B-NVFP4
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

Add `--no-drafts` to disable MTP speculation and verify 100% SHA-256 bit-exact `D0 == D1` parity. Opt-out flags: `TF_NVFP4_REG=0`, `TF_SM103_EXPERTS=0`, `TF_NVFP4_SPLIT=0`, `TF_SM103_QMMF=0`, `TF_QMMF_G=0`, `TF_NEMO_SHARED_GRAPH=0`, `TF_NEMO_PAR_SHARED=0`, `TF_NEMO_FUSE=0`, `TF_NEMO_GB300_BATCH=0`.

### Fleet v3.6 Cross-Family NVFP4 Verification (`sm_103a`, Zero Overrides)

In Fleet v3.6, `Nvfp4Experts` adds zero-SMEM `L2::256B` register-prefetched kernels (`decode_reg_body`, shape-gated to `dims >= 2048 && width >= 1024`):
- **`Nemotron-3.5-Lightning-30B` (`dims=2688, width=1856` — auto-enabled):** `TF_NVFP4_REG=1` beats `=0` across every concurrency (`+6.8%` C1 code `729.6 -> 779.4`, `+7.1%` C4 `1,434.1 -> 1,535.7`, `+3.8%` C8 `1,994.7 -> 2,071.1`, `+2.7%` C16 `2,672.8 -> 2,744.5`; `D0` C16 `2,922.2`, `0.111s` Prefill 2k), **5/5 SHA-256 `D1 == D0`**.
- **`Nemotron-3.5-Super-VL-120B` (`moe_latent_size=1024 < 2048` — auto-skipped by shape gate):** Preserves the optimal `sm_103a` 16-row Swap-AB kernel (`1,205–1,281 tok/s` C16, `0.393s` Prefill 2k, **5/5 SHA-256 `D1 == D0`**).
- **`Nemotron-3.5-Bolt-74B-24GB` (block-32 compact experts):** Invariant to `TF_NVFP4_REG`, **5/5 SHA-256 `D1 == D0`** (`0.421s` Prefill 2k).

---

## Verified Results (Greedy `temperature=0`, `max_tokens=256`, `ctx=32768`, Zero Overrides)

### 1. Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (`--vision`, `1× GB300`)

| Configuration | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 Fleet v2 (`sm_103a`, D1 MTP)** | **`420.69`** (**+30.4%**) | **`393.65`** (**+33.7%**) | **`530.76`** (**+34.2%**) | **`728.56`** (**+28.7%**) | **`1,044.17`** (**+34.9%**) | **`1,280.77`** (**+60.3%**) |
| **GB300 Fleet v2 (`sm_103a`, D0 `--no-drafts`)** | `171.42` | `170.33` | `172.25` | `521.65` | `821.78` | **`1,239.97`** |
| *GB300 v1 Baseline (MTP)* | *322.58* | *294.36* | *395.50* | *566.24* | *774.00* | *798.88* |
| *RTX PRO 6000 (`sm_120`, 128 tok)* | *296.82* | *224.30* | *274.20* | *423.77* | *622.50* | *634.26* |

**100% SHA-256 bit-exact parity (`Fleet v2 D1 == Fleet v2 D0 == v1 baseline == repeat`):**
- `code`: `68df83b814f00f33`
- `chat`: `5b896a8d34092050` (repeat deterministic `393.88 tok/s`)
- `math`: `ad8efb1e75e13380`

### 2. Nemotron-3.5-Bolt-74B-A9B-24GB (`1× GB300`)

| Configuration | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 Fleet v2 (`sm_103a`, D1 MTP)** | **`200.91`** | **`187.85`** | **`180.10`** | **`564.20`** (**+6.5%**) | **`890.17`** (**+8.2%**) | **`1,389.74`** (**+59.4%**) |
| **GB300 Fleet v2 (`sm_103a`, D0 `--no-drafts`)** | `171.36` | `172.00` | `172.12` | `536.30` | `889.80` | **`1,391.49`** (**+59.5%**) |
| *GB300 v1 Baseline (128 tok)* | *219.73* | *187.16* | *167.13* | *529.66* | *822.62* | *872.14* |
| *RTX PRO 6000 (`sm_120`, 128 tok)* | *217.83* | *185.58* | *166.01* | *521.03* | *760.81* | *799.02* |

**100% SHA-256 bit-exact parity (`D1 == D0 == repeat`):**
- `code`: `b4ef510f6e92cf53` | `chat`: `ec82cffb7e2f82d2` (repeat deterministic) | `math`: `6f37fb0d532c8af5`

### 3. Nemotron-3.5-Lightning-30B-A3B-NVFP4 (`1× GB300`, NEW)

| Configuration | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 Fleet v2 (`sm_103a`, D1 MTP)** | **`787.98`** | **`788.25`** | **`980.19`** | **`1,588.75`** | **`2,131.38`** | **`2,917.17`** |
| **GB300 Fleet v2 (`sm_103a`, D0 `--no-drafts`)** | `385.29` | `388.52` | `390.65` | `1,258.62` | `2,018.49` | **`3,038.63`** |

**100% SHA-256 bit-exact parity (`D1 == D0 == repeat`):**
- `code`: `8d11988a8e7b82a3` | `chat`: `04b010fdbc2c313d` (repeat deterministic) | `math`: `e3522a634b9c5a99`

---

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.
