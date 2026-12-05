# Qwen3.8-27B (NVFP4), Ripple-65B-Preview (NVFP4) & Inkling-2-Mini on GB300 vs. RTX PRO 6000

Reproducible recipes and side-by-side GB300 (`sm_103`) vs. RTX PRO 6000 (`sm_120`) receipts on [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). All three models achieve **100% cross-GPU SHA-256 bit-exact parity** on every prompt.

## 1. `nvidia/Qwen3.8-27B-NVFP4`

```bash
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen3.8-27B-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

| GPU | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | C16 Agg | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **GB300 (`sm_103`)** | **116.42** | **95.74** | **80.21** | **312.61** | **517.66** | **733.12** | `6da01fcc03115828` / `7688d0358453761b` / `c1d2f18202926517` |
| **RTX PRO 6000 (`sm_120`)** | 90.60 | 74.02 | 61.73 | 232.57 | 373.91 | 550.87 | **100% bit-exact** (including `prefill_2k`: `243fded0a8e0f851`) |

## 2. `ricursiveAI/Ripple-65B-Preview-NVFP4` (Looped Architecture)

```bash
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Ripple-65B-Preview-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 8
```

| GPU | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **GB300 (`sm_103`)** | **40.88** (`1.53x`) | **35.15** (`1.55x`) | **35.17** (`1.55x`) | **101.67** | **176.20** (`1.43x`) | `ae6a7bdf15d64154` / `43e49b4b51b1cd2b` / `47819ae7ce2baae7` |
| **RTX PRO 6000 (`sm_120`)** | 26.69 | 22.69 | 22.62 | 69.67 | 123.17 | **100% bit-exact** (including `prefill_2k`: `4322950eb4a9d2ed`) |

## 3. `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`)

```bash
CUDA_VISIBLE_DEVICES=0 ./tensorfold-native serve /models/Inkling-2-Mini \
  --host 127.0.0.1 --port 8082 --context 32768 --parallel 8
```

| GPU | C1 Code | C1 Chat | C1 Math | C4 Agg | C8 Agg | SHA-256 Parity |
|---|---:|---:|---:|---:|---:|---|
| **RTX PRO 6000 (`sm_120`)** | **91.06** (`1.23x`) | **80.04** (`1.24x`) | **67.90** (`1.25x`) | **199.44** | **290.53** | `634fbc7fc52ea5f1` / `c626e26e4dcaa364` / `49b787bc67346e57` |
| **GB300 (`sm_103`)** | 74.15 | 64.70 | 54.42 | 167.45 | 252.79 | **100% bit-exact** (including `prefill_2k`: `295982be13fca181`) |

**Architectural Takeaway:** On small looped footprints (`Inkling-2-Mini`), the discrete RTX PRO 6000 (`sm_120`) beats GB300 by ~23% due to lower launch/loop latency and higher boost clocks, whereas on bandwidth-bound 27B–120B+ models (`Qwen3.8-27B`, `Ripple-65B`, `Nemotron-3.5-Super-VL`, `Gemma-4-31B`), GB300's HBM3e bandwidth wins by `1.2–1.55×` — motivating our dual-tier placement where small/looped models run on RTX PRO 6000 and large frontier models run on GB300!

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).
