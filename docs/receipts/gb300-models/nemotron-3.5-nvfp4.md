# NVIDIA Nemotron-3.5-Super-VL-120B-A12B & Bolt-74B-A9B (NVFP4) on GB300 & RTX PRO 6000

Reproducible serving recipes and verified receipts for NVIDIA's Nemotron-3.5 NVFP4 models on [TensorFold](https://github.com/ashhart/TensorFold) (`sm_103` + `sm_120`, Apache-2.0):

1. [`nvidia/Nemotron-3.5-Super-VL-120B-A12B-NVFP4`](https://huggingface.co/nvidia/Nemotron-3.5-Super-VL-120B-A12B-NVFP4) (120B-A12B hybrid Mamba-Transformer MoE with vision tower & built-in MTP)
2. [`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB) (74B-A9B compact MoE with built-in MTP)

## Reproducible Launch Commands

```bash
# Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (with vision tower)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16 --vision

# Nemotron-3.5-Bolt-74B-A9B-24GB
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

## Verified Results (Greedy `temperature=0`, `seed=42`, `max_tokens=128`)

### Nemotron-3.5-Super-VL-120B-A12B-NVFP4 (`--vision`)

| GPU | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 (`sm_103`)** | **322.58** | **294.36** | **364.22** | **566.24** | **744.10** | **798.88** |
| **RTX PRO 6000 (`sm_120`)** | 296.82 | 224.30 | 274.20 | 423.77 | 622.50 | 634.26 |

Both GPUs are 100% deterministic on repeat runs (`GB300 chat`: `ca6384ba831b8ba1`, `RTX PRO 6000 chat`: `4305ef3b74fcc370`, `prefill_2k` identical across both GPUs: `09a4e2a0cfe59f9d`).

### Nemotron-3.5-Bolt-74B-A9B-24GB

| GPU | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C4 Agg (tok/s) | C8 Agg (tok/s) | C16 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| **GB300 (`sm_103`)** | **219.73** | **187.16** | **167.13** | **529.66** | **822.62** | **872.14** |
| **RTX PRO 6000 (`sm_120`)** | 217.83 | 185.58 | 166.01 | 521.03 | 760.81 | 799.02 |

**100% cross-GPU SHA-256 bit-exact parity** on every prompt across GB300 and RTX PRO 6000:
- `code`: `81125cba41dc1e78`
- `chat`: `dd05d7c35d22ae54` (repeat run deterministic)
- `math`: `34bee508965ebded`
- `prefill_2k`: `94f9bf9ff46ff596`

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).
