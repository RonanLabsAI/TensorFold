# DeepSeek-V4.1-Flash-1017 (`552B` MoE + 190 GB Engram + `DSpark`, `EXL3 2.7bpw`) — 1× & 2× NVIDIA GB300 (`sm_103`, Dual-Rail RoCE v2)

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

| Workload | `2× DGX Spark (GB10)` (Published) | **`1× NVIDIA GB300`** | **`2× GB300 TP=2` (Python, RoCE)** | **`2× GB300 TP=2` (Native Zig, RoCE)** | **`2× GB300 TP=2` (Native Zig + `GB300_PLAN`)** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Model Load (warm)** | ~45–60 s | `45 s` | `45 s` | **`11.7 s`** (`15 s` HTTP ready) | **`11.7 s`** (`15 s` HTTP ready) |
| **VRAM / GPU** | ~95 GiB | `191.2 GiB` (`65.5` free) | `93.4 GiB` (`163` free) | `99.0 GiB` (`141` free) | `99.0 GiB` (`141` free) |
| **C1 Math** (`7^100 mod 13`) | — | `214.43 tok/s` | `248.76 tok/s` (`260.8` tuned) | `247.68 tok/s` (SHA exact) | **`281.92 tok/s`** (**+31.5%** vs 1×) |
| **C1 Code** (Zig ring buffer) | `87.5–100.7 tok/s` | `182.75 tok/s` | **`237.71 tok/s`** | **`238.63 tok/s`** (`FIX_K=5`) / `228.7` auto | `184.97 tok/s` (path shift) |
| **C1 Chat** (RoCE v2 RDMA) | `53.1–59.4 tok/s` | `139.58 tok/s` | `176.06 tok/s` | **`181.25 tok/s`** repeat (`174.0` cold, SHA exact) | `166.20 tok/s` (`170.7` repeat) |
| **Prefill 1.7k** (`1,664` in + `32` out) | — | `1.184 s` | `0.795 s` (`0.543 s` w/ `CHUNK=2048`) | **`0.445 s`** (**2.67×** vs 1×, SHA exact) | `0.473 s` (SHA exact) |
| **C2 Concurrent** | — | `205.70 tok/s agg` | `272.18 tok/s agg` | `268.67 tok/s agg` | **`279.59 tok/s agg`** (`141.8` med) |
| **C4 Concurrent** | `110.8–117.9 tok/s` | `261.66 tok/s agg` | `353.46 tok/s agg` (`361.0` tuned) | `371.92 tok/s agg` (`98.8` med) | **`381.61 tok/s agg`** (**+45.8%** vs 1×) |
| **C8 Concurrent** | — | — | `450.50 tok/s agg` (`R=16`) | `502.55 tok/s agg` (`65.3` med) | **`505.40 tok/s agg`** (**+12.2%** vs Py TP=2) |
| **C16 Concurrent** | — | — | `531.90 tok/s agg` (`R=32`) | **`551.33 tok/s agg`** (`34.5` min/med/max) | `547.32 tok/s agg` (`34.2` min/med/max) |

### Key `2× GB300 TP=2` Tuning Findings

1. **Native Zig (`tensorfold-native` + `tf-dsv41-lanes`, `deepseek-v41-zig-tp2` with `sm_103` AOT kit + RoCE GID index support):**
   - Eliminating the Python host scheduling loop (`124.8 ms` CPU overhead measured in `prof_decode.py`) cuts warm load time from `45 s` → **`11.7 s`** (`89.6 GiB` binary rank cache read in `8.4 s`), cuts `1,664`-token prefill from `0.795 s` → **`0.445 s`** (`1.79×` faster, SHA-256 bit-exact `698d412a5d0f4937`), and lifts high-concurrency scaling to **`371.9–381.6 tok/s` C4**, **`502.6–505.4 tok/s` C8**, and **`551.3 tok/s` C16** (`34.48 tok/s` min/median/max — zero tail jitter).
2. **152-SM GB300 EXL3 Linear Plan (`TF_EXL3_GB300_PLAN=1`):**
   - Stock EXL3 `plan(k, n, blocks=192, min_tiles=8)` was sized for 48-SM GB10 (`nb < 64 -> wk=4`). On 152-SM GB300, narrow projections (`wo_a` `4096×1024`, `wkv` `5120×512`, `wq_a` `5120×1280`) run `1.21–1.41×` faster with `wk=8, blocks=512, min_tiles=2` (`sk=16,wk=8` on `wo_a`), pushing Native Zig C1 Math to **`281.92 tok/s`**, C2 to **`279.59 tok/s`**, C4 to **`381.61 tok/s`**, and C8 to **`505.40 tok/s`**. Because changing split-K reduction order can perturb near-tie greedy tokens on some prompts (e.g., shifting the reasoning path on C1 code), `TF_EXL3_GB300_PLAN=1` is opt-in (default `0` preserves 100% stock bit-identity).
3. **Dual-Rail RoCE RDMA Ring (`TF_RDMA_DEVICES=mlx5_0,mlx5_1`, `TF_ROCE_GID_INDEX=3`):**
   - Both Python and Native Zig engines run decode gathers directly over ConnectX-7 RDMA writes (`[tensorfold] decode gathers over RDMA writes`). The `4.25 MiB` RDMA ring slot fits `TF_DS_ROUND_ROWS=16` cleanly; `TF_DS_PREFILL_CHUNK=2048` cuts Python `2× GB300` 1.7k prefill from `0.814 s` → `0.543 s` (`1.50×`, SHA exact).
4. **Official `FP8 + MXFP4` Native `sm_103a` Engine (Shipped on `ronanlabs/gb300-fleet-turbo`, V17 — Zero Sidecar!):**
   - Official `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`475.2 GiB` total = `190 GiB` Engram + `~285 GiB` GPU weights: `F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` 384 routed experts) now runs end-to-end natively in Zig + `sm_103a` CUDA (V17: hardware `cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0`, multi-tile down, Grace/HBM CTA interleave, Auto-HotSwap, native sparse attention + indexer, adaptive 2/4-chunk BF16 RDMA ring) with **100% SHA-256 bit-exact `D0 == D1 == repeat` parity** and zero sidecar:
     - **`2× GB300 TP=2` (`157.0 GiB/GPU`, `83.3 GiB` free at `131k` ctx):** **`481.1 tok/s` C1 Math** (`+70.7%` vs EXL3!), **`445.4` C1 Code** (`+86.7%`), **`325.1` C1 Chat** (`+79.4%`), **`772.3` C4**, **`1,169.3` C8**, **`1,574.5 tok/s` C16** (`+185.6%` vs EXL3!, **`1,417.0`** plain D0).
     - **`1× GB300 TP=1` (Single Workstation, Zero RDMA/NCCL, `70/384` Grace NVLink-C2C Auto-HotSwap, `240.8 GiB` HBM3e):** **`388.3 tok/s` C1 Math** (`+37.7%` faster than `2× GB300` EXL3!), **`336.5` C1 Code**, **`276.6` C1 Chat**, **`595.4` C4**, **`910.3` C8**, **`1,113.7 tok/s` C16** (`2.02×` faster than `2× GB300` EXL3 on ONE GPU!).
   - **Fleet v3.5 / v3.6 Unified Binary (`tensorfold-native` `1× GB300`, Zero Overrides):** Now ships directly inside the unified `tensorfold-native` binary with auto-enabled `sm_103` low-free-VRAM MXFP8 dense (`free_vram < 32 GiB`, opt-out `TF_DS_DENSE_MXFP8=0`) and `.plain_streams = 12` (opt-out `TF_DS_PLAIN_STREAMS=0`) eliminating C16 D1 drafting jitter — delivering **`318.3 / 258.6 / 363.8 tok/s`** C1, **`349.2`** C2, **`503.6`** C4, **`722.0`** C8, and **`1,061.8` (D1) / `1,064.4` (D0) tok/s** C16 with **5/5 SHA-256 `D1 == D0`** (`code=2c4b342e46b0a2da`, `chat=9b41d8604aea2cf7`, `math=9dc103b0260bdd46`, `prefill_2k=698d412a5d0f4937`). See [gb300-fleet-v35.md](gb300-fleet-v35.md).
   - See `docs/receipts/dsv41-gb300-fp8-mxfp4/README.md` on `ronanlabs/gb300-fleet-turbo` for full V17 `TP=2` (`tf-dsv41-lanes`) recipes and hashes.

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
