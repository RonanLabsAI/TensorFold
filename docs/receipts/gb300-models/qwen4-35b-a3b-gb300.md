# Qwen4-35B-A3B (Full BF16 & Official FP8) on `1× NVIDIA GB300` — Fleet v3.6 Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> Native safetensors bring-up and Fleet v3.6 (`sm_103a`) optimization for **both** official Dec 4, 2026 Qwen4 checkpoints — full unquantized BF16 **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** — running on **`1× NVIDIA GB300`** with **zero environment overrides required**.

---

## 1. Architecture & Fleet v3.6 Stack

Both official checkpoints share the 40-layer `qwen4_moe` hybrid architecture (`hidden=2048`, `256` experts top-`8`, `moe_intermediate=512`, `hc_count=4`, `30` GDN linear-attention layers, `10` QSA indexed-attention layers, `1` sharded PLE layer at layer `2`, `vocab=248,320`, `1M` native context, plus built-in `mtp.layers.0`):

- **`Qwen/Qwen4-35B-A3B-FP8` (Official FP8, `57 GiB` on disk, `11.7 s` load):** Zero-spill (`STACK:0`) `CW=4` shared-X / `L2::256B` FP8 prompt experts (`tf_fp8_expert_prompt_*_cw4`, `prompt_from=128`), down-only `PF=4` zero-SMEM FP8 decode (`tf_fp8_expert_fast_down_bf16_pf4`), 4-warp split-K SwiGLU/down small-batch kernels (`sk4_max=32`, `dn_sk4_max=8`), native `mtp.layers.0` speculative decoding, 16-stream batched QSA + fused HC boundaries, 8-CTA `qwen4_hc_dense_mix_fast`, dual-width batched GDN (`1024`/`256` threads), per-table PLE shard cache + FP8 LUT, WY-GDN chunked prefill, and auto-enabled **`1024`-row prefill chunks** (`weights < 50 GiB`).
- **`Qwen/Qwen4-35B-A3B` (Full BF16, `106 GiB` on disk, `13.4 s` load):** All dense/QSA/GDN/HC/MTP/PLE optimizations above, GPU-packed BF16 routed experts (`sk4_max=7`), and auto-preserved **`512`-row prefill chunks** (`weights >= 50 GiB`) to maintain peak C2/C4/C16 decode locality.
- **Zero-asset tokenizer compat:** `zig/src/server/hf_text_files.zig` automatically loads `tokenizer-compat/{tokenizer.json,chat_template.jinja}` bundled inside the official Qwen4 checkpoints.

---

## 2. Reproducible Launch Recipes (`1× GB300`, Zero Overrides)

```bash
# Official 128x128 FP8 routed experts + BF16 dense (11.7s load, auto 1024-row prefill + prompt_cw4 + down_pf4)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Full unquantized BF16 (13.4s load, auto 512-row prefill)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Registered Escape-Hatch Flags (Zero Overrides Required on GB300)

- `TF_FP8_PROMPT_CW4=0` / `TF_FP8_PF4=0`: Disable `sm_103a` `CW=4` FP8 prefill or down-only `PF=4` decode.
- `TF_QWEN4_PREFILL_CHUNK=<N>`: Override prefill chunk width (`16..1024`; default `1024` for FP8 `< 50 GiB`, `512` for BF16 `>= 50 GiB`, with automatic halving fallback on smaller GPUs).
- `TF_QWEN4_WY_GDN=0`: Exact FP32 GDN prefill fallback (disables TF32 WY-GDN prefill).
- `TF_QWEN4_MTP=0` or `--no-drafts`: Disable native `mtp.layers.0` speculation.
- `TF_QWEN4_FAST_BF16=0` / `TF_QWEN4_GRAPHS=0`: Reference scalar BF16 / disable CUDA Graph LRU.

---

## 3. Verified GB300 Fleet v3.6 Receipts (`1× GB300`, Unified `sm_103,120`, Greedy `temperature=0`, `max_tokens=256`, Zero Overrides)

| Model | Load (`32k`, `16` streams) | C1 Code / Chat / Math | C2 Agg | C4 Agg | **C16 Agg (256t)** | **Prefill 2k / 9k / 16k (`eff_tok/s`)** | Determinism / Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen/Qwen4-35B-A3B-FP8`** *(v3.6)* | `11.7 s` | **`340.3 / 305.4 / 390.5`** *(warm `370.9 / 319.7 / 411.7`)* | **`424.8`** (`213.3` med) | **`696.6`** (`174.3` med) | **`1,974.6 tok/s`** (`123.7` med) | **`10,052 / 16,643 / 17,313`** (`0.259s / 0.772s / 1.334s`) | Bit-exact C1 code (`969a84718693991e`) + repeat (`931fe95f2e63af2a`) |
| **`Qwen/Qwen4-35B-A3B`** *(BF16, v3.6)* | `13.4 s` | **`296.8 / 287.6 / 337.6`** *(warm `348.2 / 288.1 / 352.1`)* | **`379.9`** (`190.8` med) | **`635.9`** (`159.1` med) | **`1,562.2 tok/s`** *(v3.5 `1,579.3`)* | **`10,010 / 15,449 / 16,366`** (`0.261s / 0.832s / 1.411s`) | Repeat deterministic (`ef8e55efe0ca8155`) |

---

## 4. Full Optimization Progression (`1× GB300`, `12.8× – 16.5×` End-to-End Speedup)

| Stage | What Changed | BF16 C1 Code | BF16 C16 Agg | FP8 C1 Code | FP8 C16 Agg | FP8 16k Prefill |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline Bring-Up** | Native safetensors BF16/FP8 routed experts + scalar Qwen4 projections | `27.7` | `122.4` | `24.8` | `119.6` | — |
| **Fleet v2 (Phases 1–3.5)** | Vectorized BF16 GEMV + `cuBLASLt` + zero-copy ping-pong + batched GDN + small-N GEMV + Graphs + 4-warp split-K SwiGLU | `178.7` | `899.6` | `190.0` | `890.1` | — |
| **Fleet v3.0 / v3.2** | Native `mtp.layers.0` speculative decode + 16-stream batched QSA + fused HC + weight fusion + WY-GDN `M=512` | `264.4` | `1,423.5` | `227–297` | `1,487.8` | `8,767` |
| **Fleet v3.5** | FP8 down split-K + PLE shard cache & FP8 LUT + QSA tile/fused attn + 8-CTA HC dense mix + dual-width GDN | `348.2` | **`1,579.3`** | **`370.9`** | `1,952.2` | `16,552` |
| **Fleet v3.6 (Current)** | Zero-spill `CW=4` FP8 prefill (`prompt_from=128`) + down-only `PF=4` FP8 decode + weight-aware `1024`/`512` prefill chunk | `296.8–348.2` (**12.6×**) | **`1,562.2`** (**12.8×**) | `340.3–370.9` (**15.0×**) | **`1,974.6`** (**16.5×**) | **`17,313 eff_tok/s`** (**+97.5%** vs v3.2) |
