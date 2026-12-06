# Qwen3.8-27B (NVFP4), Ripple-65B-Preview (NVFP4) & Inkling-2-Mini on GB300 (`sm_103a`) vs. RTX PRO 6000

Reproducible recipes and Fleet v2 (`sm_103a` Swap-AB `qmmf`/`prompt16`) receipts on [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0). All three models achieve **100% SHA-256 bit-exact parity** against baseline and across repeats.

## 1. `nvidia/Qwen3.8-27B-NVFP4` (+ Optional `z-lab/Qwen3.8-27B-DFlash2`)

```bash
# Plain (highest C16 batch throughput: 985.7 tok/s)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen3.8-27B-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# With lossless DFlash2 speculative drafter (peak C1: 444.9 tok/s math, 342.8 tok/s code)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen3.8-27B-NVFP4 \
  --drafter /models/Qwen3.8-27B-DFlash2 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

| Configuration | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity (`256` tok) |
|---|---:|---:|---:|---:|---:|---:|---|
| **GB300 Fleet v2 + `DFlash2` (`256` tok)** | **`342.80`** (**2.65×**) | **`284.25`** (**2.67×**) | **`444.92`** (**4.55×**) | **`560.82`** (`142.4` med) | `617.58` | `898.92` | `0a35fe75fe97496c` / `79ae043342f7e3ac` / `98e3fb7246bacd22` (**100% exact!**) |
| **GB300 Fleet v2 Plain (`sm_103a`, `256` tok)** | **`129.49`** (**+24.7%**) | **`106.38`** | **`97.88`** | **`365.25`** | **`625.14`** | **`985.71`** (**+18.4%**) | `0a35fe75fe97496c` / `79ae043342f7e3ac` / `98e3fb7246bacd22` |
| *GB300 v1 HW FP4 (`256` tok)* | *103.80* | *—* | *—* | *—* | *—* | *832.22* | `0a35fe75fe97496c` (**100% bit-exact!**) |
| *GB300 v1 Baseline (`128` tok)* | *116.42* | *95.74* | *80.21* | *312.61* | *517.66* | *733.12* | *`6da01fcc03115828` (128 tok)* |
| *RTX PRO 6000 (`sm_120`, `128` tok)* | *90.60* | *74.02* | *61.73* | *232.57* | *373.91* | *550.87* | *Cross-GPU bit-exact* |

## 2. `ricursiveAI/Ripple-65B-Preview-NVFP4` (Looped Architecture)

```bash
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Ripple-65B-Preview-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 8
```

| Configuration | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | SHA-256 Parity (`256` tok) |
|---|---:|---:|---:|---:|---:|---|
| **GB300 Fleet v2 (`sm_103a`, `256` tok)** | **`47.45`** (**+16.0%**) | **`41.39`** (**+17.8%**) | **`42.09`** (**+19.7%**) | **`133.83`** (**+31.6%**) | **`226.60`** (**+28.3%**) | `c041fb8d4705555a` / `f504992145d798ae` / `1867baf3940a99b1` (repeat exact) |
| *GB300 v1 HW FP4 (`256` tok)* | *40.40* | *—* | *—* | *—* | *176.62* | *Repeat deterministic* |
| *GB300 v1 Baseline (`128` tok)* | *40.88* | *35.15* | *35.17* | *101.67* | *176.20* | *Cross-GPU bit-exact* |
| *RTX PRO 6000 (`sm_120`, `128` tok)* | *26.69* | *22.69* | *22.62* | *69.67* | *123.17* | *Cross-GPU bit-exact* |

*(Note: TensorFold's CUDA `ripple` backend does not currently load external `--drafter` checkpoints; serve without `--drafter`.)*

## 3. `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)

```bash
# Recommended placement: RTX PRO 6000 (device 0) — 1.23x faster than GB300 on small looped footprints
CUDA_VISIBLE_DEVICES=0 ./tensorfold-native serve /models/Inkling-2-Mini \
  --host 127.0.0.1 --port 8082 --context 32768 --parallel 8
```

| Configuration | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **RTX PRO 6000 (`sm_120`, `128` tok — fastest tier)** | **`91.06`** (`1.23×`) | **`80.04`** (`1.24×`) | **`67.90`** (`1.25×`) | **`199.44`** | **`290.53`** | Cross-GPU bit-exact |
| **GB300 Fleet v2 (`sm_103a`, `256` tok)** | `75.52` | `59.39` | `55.14` | `161.20` | `238.14` | `574ea5a813e1b744` / `836256406818624f` / `4c357a446c31c46f` (repeat exact) |
| *GB300 v1 (`128` tok)* | *74.15* | *64.70* | *54.42* | *167.45* | *252.79* | *Cross-GPU bit-exact* |

**Architectural Takeaway:** Fleet v2's `sm_103a` Swap-AB `qmmf` + `prompt16` kernels speed up dense NVFP4 models on GB300 dramatically — **`+24.7%` C1 / `+18.4%` C16 on `Qwen3.8-27B`** (`985.7 tok/s`) and **`+16.0–31.6%` on `Ripple-65B-Preview`** (`226.6 tok/s` C8) — while on tiny looped footprints (`Inkling-2-Mini`), the discrete RTX PRO 6000 (`sm_120`) remains the faster tier by `~23%`, confirming dual-tier placement on DGX Station GB300.

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.
