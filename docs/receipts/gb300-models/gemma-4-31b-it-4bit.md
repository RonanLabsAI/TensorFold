# Gemma-4-31B-it (4-bit) + DFlash on DGX Station GB300 (`sm_103a`) & RTX PRO 6000

Reproducible serving recipe and verified Fleet v2 throughput + bit-exactness receipts for [`mlx-community/gemma-4-31B-it-4bit`](https://huggingface.co/mlx-community/gemma-4-31B-it-4bit) with [`z-lab/gemma-4-31B-it-DFlash`](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) speculative drafting on [TensorFold](https://github.com/RonanLabsAI/TensorFold) (`sm_103a` + `sm_120`, Apache-2.0).

## Hardware & Build

- **GPUs Tested:** NVIDIA GB300 (`sm_103a`, 251 GiB usable unified VRAM) and NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 95.6 GiB GDDR7)
- **Binary:** Unified ARM64 `tensorfold-native` compiled with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`

## Reproducible Launch Commands

```bash
# Download model and DFlash drafter
hf download mlx-community/gemma-4-31B-it-4bit --local-dir /models/gemma-4-31b-4bit
hf download z-lab/gemma-4-31B-it-DFlash --local-dir /models/gemma-4-31b-dflash

# Serve on GB300 (plain — highest C16 batch throughput: 711.1 tok/s)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/gemma-4-31b-4bit \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Serve on GB300 with lossless DFlash speculative drafting (peak C1: 393.3 tok/s math)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/gemma-4-31b-4bit \
  --drafter /models/gemma-4-31b-dflash \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

## Verified Results (Greedy `temperature=0`, `ctx=32768`, Zero Overrides)

| Hardware & Mode | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 Fleet v2 (`sm_103a`) + DFlash (`256` tok)** | **`189.22`** (**+42.4%**) | **`167.69`** | **`393.25`** (**5.19×** vs plain!) | **`405.49`** (**+34.2%**) | **`486.66`** (**+16.8%**) | `586.72` (**+38.5%**) |
| **GB300 Fleet v2 (`sm_103a`) Plain (`256` tok)** | `80.17` | `73.00` | `75.70` | `259.30` | `452.07` | **`711.06`** (**+37.6%**) |
| *GB300 v1 + DFlash (`128` tok)* | *132.90* | *166.41* | *317.32* | *302.17* | *416.80* | *423.57* |
| *GB300 v1 Plain (`128` tok)* | *70.43* | *71.45* | *71.92* | *217.13* | *363.61* | *516.82* |
| *RTX PRO 6000 (`sm_120`) + DFlash (`128` tok)* | *112.26* | *138.68* | *272.46* | *255.66* | *364.66* | *416.44* |
| *RTX PRO 6000 (`sm_120`) Plain (`128` tok)* | *60.31* | *60.57* | *60.79* | *186.45* | *314.33* | *455.89* |

## Drafted vs. Plain SHA-256 Bit-Exact Parity (`256` tok)

Fleet v2 GB300 Plain and GB300 + DFlash produced **100% identical SHA-256 output hashes** on every prompt plus repeat determinism:

- `code`: `f2702db6001c7f91` (`DFlash == Plain` exact)
- `chat`: `b9466d97225989a3` (`DFlash == Plain == repeat` exact)
- `math`: `20302f8d1a2fb9e0` (`DFlash == Plain` exact)

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs.
