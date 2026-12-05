# DeepSeek-V4.1-Flash-1017 (`552B` MoE + 190 GB Engram + `DSpark`, `EXL3 2.7bpw`) — 1× NVIDIA GB300 (`sm_103`)

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs** (tested with the `bertholomus/TensorFold` `deepseek-v41-tp2` EXL3+Triton engine on `sm_103`, plus `-Ddsv41-sm=103` enabled in our native Zig build).

---

## Summary

**DeepSeek-V4.1-Flash-1017** (`552B` total MoE parameters, 40 layers, 384 routed experts/layer, 190 GB host-resident Engram tables, and 3-stage `DSpark` speculative drafting) in sensitivity-allocated **`EXL3 2.7bpw`** (`object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold`, `185.2 GiB`) runs **on a single NVIDIA GB300 (`sm_103`, `256.7 GiB` HBM3e)** with **`65.5 GiB` HBM3e free** — delivering **more than `2×` the speed of two DGX Sparks (`2× GB10`) combined on a single GPU**:

- **Single-stream with `DSpark` (`--mtp-drafts 5`):**
  - **C1 Math:** **`214.43 tok/s` E2E** (**`234.2 tok/s` decode**, **`2.41×`** over plain)
  - **C1 Code:** **`182.75 tok/s` E2E** (**`2.13×`** over plain, **`1.8–2.1×`** faster than `2× GB10`)
  - **C1 Chat:** **`139.58 tok/s` E2E** (`139.81` repeat, **`153.8 tok/s` decode**, **`1.61×`** over plain, **`2.35–2.63×`** faster than `2× GB10`)
- **Concurrent throughput (4 parallel streams, shared `65,536`-token window, 64 round CUDA graphs + 4 drafter graphs):**
  - **C2 Concurrent:** **`205.70 tok/s` aggregate** (`105.24 tok/s` median/stream)
  - **C4 Concurrent:** **`261.66 tok/s` aggregate** (`67.07 tok/s` median/stream — **`2.22–2.36×`** faster than `2× GB10`'s `110.8–117.9 tok/s` C4)
- **Prefill (`1,664` prompt tokens):** **`0.98 s` TTFT** (`1,698 tok/s` prefill, `1.184 s` total with 32-token reply)
- **Memory footprint on `1× GB300`:** **`184.4 GiB` weights / `191.2 GiB` VRAM** out of `256.7 GiB` HBM3e (**`65.5 GiB` free**), plus `190 GiB` unquantized 1017 Engram tables served via async `aio` from host RAM (`439.9 GiB` host RAM free)
- **Warm reload time:** **`45 s`** (`34 s` weight load across all 40 layers + 3-stage `DSpark`, after initial `sm_103` EXL3 extension build)
- **Exactness:** **100% SHA-256 bit-exact parity** between `DSpark` 5-draft and Plain (`--no-drafts`) across **all 4 prompts** (`code`, `chat`, `math`, `prefill_2k`) plus repeat determinism!

---

## Hardware & Software

| Component | Configuration |
| :--- | :--- |
| GPU | `1× NVIDIA GB300` (`sm_103`, `256,703 MiB` HBM3e, single workstation) |
| Driver / Container | NVIDIA `595.99.02` / NGC PyTorch `26.07` (`PyTorch 2.13`, `CUDA 13.3`, `Triton 3.7.1`) |
| Checkpoint | `object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold` (`rev 5f4cf4b55d94`, `185.2 GiB`) |
| Engram Tables | `deepseek-ai/DeepSeek-V4.1-Flash-1017` shards `00047` & `00048` (`190 GiB`, host-resident `aio`) |
| Native `sm_103` Extensions | Auto-built for `TORCH_CUDA_ARCH_LIST=10.3` (`exl3_linear_v7`, `exl3_experts_v19`, `exl3_l2_prefetch_v6`) |
| Context / Parallel | `--context 65536 --parallel 4 --mtp-drafts 5` (`64` round CUDA graphs + `4` drafter graphs) |

---

## Benchmark Results (Greedy `temperature=0`, `max_tokens=256`)

| Workload | `DSpark` 5-Draft (`1× GB300`) | Plain (`--no-drafts`, `1× GB300`) | `DSpark` Speedup | SHA-256 (16-hex, `DSpark == Plain`) |
| :--- | ---: | ---: | ---: | :--- |
| **C1 Code** (Zig ring buffer) | **182.75 tok/s** | 85.75 tok/s | **2.13×** | `eaf9567fa4b2cb34` (exact) |
| **C1 Chat** (RoCE v2 RDMA) | **139.58 tok/s** (`153.8` dec) | 86.57 tok/s | **1.61×** | `7226f1f8eac17ffe` (exact) |
| **C1 Chat (Repeat)** | **139.81 tok/s** | 86.65 tok/s | **1.61×** | `7226f1f8eac17ffe` (exact) |
| **C1 Math** (`7^100 mod 13`) | **214.43 tok/s** (`234.2` dec) | 89.03 tok/s | **2.41×** | `c35d95e7944204b7` (exact) |
| **Prefill 1.7k** (`1,664` in + `32` out) | **`1.184 s` wall** (`0.98 s` TTFT) | `1.360 s` wall | **1.15×** | `698d412a5d0f4937` (exact) |
| **C2 Concurrent** (2 × 256 tok) | **205.70 tok/s agg** (`105.2` med) | 145.49 tok/s agg (`72.8` med) | **1.41×** | Exact |
| **C4 Concurrent** (4 × 256 tok) | **261.66 tok/s agg** (`67.1` med) | 222.68 tok/s agg (`55.7` med) | **1.18×** | Exact |

### Comparison vs Published `2× DGX Spark (GB10)` Numbers (Same `2.7bpw` Checkpoint)

| Workload | `2× DGX Spark (GB10)` (Published) | **`1× NVIDIA GB300` (This Run)** | Speedup (`1× GB300` vs `2× GB10`) |
| :--- | ---: | ---: | ---: |
| 1-stream code | `87.5–100.7 tok/s` | **`182.75 tok/s`** | **`1.81–2.09×`** (half the nodes!) |
| 1-stream prose / chat | `53.1–59.4 tok/s` | **`139.58 tok/s`** (`153.8` dec) | **`2.35–2.63×`** |
| 4-stream aggregate | `110.8–117.9 tok/s` | **`261.66 tok/s`** | **`2.22–2.36×`** |

---

## Reproducible Launch Recipe (`1× NVIDIA GB300`, `sm_103`)

1. Download the `EXL3 2.7bpw` checkpoint + the two official 1017 Engram shards + chat template:

```bash
hf download object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold \
  --revision 5f4cf4b55d94 --local-dir /models/dsv41-exl3-2.7bpw

hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --include model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json config.json \
  --local-dir /models/dsv41-engram

curl -fsSL https://raw.githubusercontent.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/main/chat/chat_template.jinja \
  -o /models/dsv41-exl3-2.7bpw/chat_template.jinja
```

2. Clone `bertholomus/TensorFold` (`deepseek-v41-tp2`) and serve on `1× GB300` inside `nvcr.io/nvidia/pytorch:26.07-py3`:

```bash
git clone --depth 1 -b deepseek-v41-tp2 https://github.com/bertholomus/TensorFold.git /opt/tf-dsv41-py

docker run --rm --gpus device=1 --ipc=host --network host --ulimit memlock=-1 \
  -v /opt/tf-dsv41-py:/tf-py \
  -v /models:/models \
  -v /var/cache/dsv41:/cache \
  -e PYTHONPATH=/tf-py/src \
  -e TORCH_EXTENSIONS_DIR=/cache/torch_ext \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e TORCH_CUDA_ARCH_LIST=10.3 \
  -e TF_DS_ENGRAM=/models/dsv41-engram \
  -e TF_DS_TOKEN_MAP=/cache/dsv41_token_map.json \
  -e TF_DS_GRAPHS=1 -e TF_DS_HC_SIDE=1 -e TF_DS_L2_PREFETCH=1 \
  -e TF_DS_ENGRAM_AIO=1 -e TF_DS_REPLAY_FLOOR=1 -e TF_DS_IDX_SPLIT=1 \
  nvcr.io/nvidia/pytorch:26.07-py3 \
  python3 -m tensorfold serve /models/dsv41-exl3-2.7bpw \
    --host 127.0.0.1 --port 8095 --context 65536 --parallel 4 --mtp-drafts 5
```

Add `--no-drafts` to verify 100% SHA-256 bit-exact parity against plain decoding.

### Native Zig `tensorfold-dsv41` Build Note

In this repository (`RonanLabsAI/TensorFold`), `zig/build/dsv41_images.zig` and `zig/build/dsv41_cuda.zig` now accept `-Ddsv41-sm=103` (default `121`) so all 32 native DeepSeek-V4.1 CUDA fatbins build for GB300 `sm_103`. CPU asset prep (`engram-token-map.bin` + 97 AOT specs) is archived in [deepseek-v4.1-flash-prep.md](deepseek-v4.1-flash-prep.md).
