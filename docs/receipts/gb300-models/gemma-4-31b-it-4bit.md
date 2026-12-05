# Gemma-4-31B-it (4-bit) + DFlash on DGX Station GB300 & RTX PRO 6000

Reproducible serving recipe and verified throughput + bit-exactness receipts for [`mlx-community/gemma-4-31B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-31B-it-4bit) with [`z-lab/gemma-4-31B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) speculative drafting on [TensorFold](https://github.com/ashhart/TensorFold) (`sm_103` + `sm_120`, Apache-2.0).

## Hardware & Build

- **GPUs Tested:** NVIDIA GB300 (`sm_103`, 251 GiB usable unified VRAM) and NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 95.6 GiB GDDR7)
- **Binary:** Unified ARM64 `tensorfold-native` compiled with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast` (zero code changes required for `gemma4`)

## Reproducible Launch Commands

```bash
# Download model and DFlash drafter
hf download mlx-community/gemma-4-31B-it-4bit --local-dir /models/gemma-4-31b-4bit
hf download z-lab/gemma-4-31B-it-DFlash --local-dir /models/gemma-4-31b-dflash

# Serve on GB300 (plain)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/gemma-4-31b-4bit \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Serve on GB300 with lossless DFlash speculative drafting
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/gemma-4-31b-4bit \
  --drafter /models/gemma-4-31b-dflash \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

## Verified Results (Greedy `temperature=0`, `seed=42`, `max_tokens=128`)

| Hardware & Mode | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 (`sm_103`) Plain** | 70.43 | 71.45 | 71.92 | 217.13 | 363.61 | **516.82** |
| **GB300 (`sm_103`) + DFlash** | **132.90** (`1.89x`) | **166.41** (`2.33x`) | **317.32** (`4.41x`) | **302.17** | **416.80** | 423.57 |
| **RTX PRO 6000 (`sm_120`) Plain** | 60.31 | 60.57 | 60.79 | 186.45 | 314.33 | 455.89 |
| **RTX PRO 6000 (`sm_120`) + DFlash** | 112.26 (`1.86x`) | 138.68 (`2.29x`) | 272.46 (`4.48x`) | 255.66 | 364.66 | 416.44 |

## Cross-GPU & Drafted vs. Plain SHA-256 Parity

All four configurations (GB300 Plain, GB300 + DFlash, RTX PRO 6000 Plain, RTX PRO 6000 + DFlash) produced **100% identical SHA-256 output hashes** on every prompt:

- `code`: `1b100cd51713be46` (4/4 exact match)
- `chat`: `2a9ffd1530239164` (4/4 exact match; repeat run deterministic)
- `math`: `c19b1e78f9a55fc7` (4/4 exact match)
- `prefill_2k`: `de3ffe86b60ce43d` (4/4 exact match)

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).
