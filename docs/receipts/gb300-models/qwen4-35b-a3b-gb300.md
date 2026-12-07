# Qwen4-35B-A3B (Full BF16 & Official FP8) on `1× NVIDIA GB300` — Native Bring-Up & Turbo Receipts

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> Native safetensors bring-up and GB300 (`sm_103a`) optimization for **both** official Dec 4, 2026 Qwen4 checkpoints — full unquantized BF16 **`Qwen/Qwen4-35B-A3B`** and **`Qwen/Qwen4-35B-A3B-FP8`** — running on **`1× NVIDIA GB300`** with **zero environment overrides required** and **100% SHA-256 `TF_QWEN4_GRAPHS=1 == 0 == repeat` bit-exact parity**.

---

## 1. Architecture & Native Safetensors Bring-Up

Both official checkpoints share the 40-layer `qwen4_moe` hybrid architecture (`hidden=2048`, `256` experts top-`8`, `moe_intermediate=512`, `hc_count=4`, `30` GDN linear-attention layers, `10` QSA indexed-attention layers, `1` sharded PLE layer at layer `2`, `vocab=248,320`, `1M` native context):

- **`Qwen/Qwen4-35B-A3B` (Full BF16, `106 GiB` on disk):** Stores routed experts as fused 3D BF16 tensors (`mlp.experts.gate_up_proj [256, 1024, 2048]` and `down_proj [256, 2048, 512]`) and BF16 sharded PLE tables. GPU-packed at load via `tf_bf16_experts_pack_pair` / `tf_bf16_experts_pack` into MMA fragment tiles (`13.1 s` load, `94.2 GiB` VRAM at `32k` context / `16` streams).
- **`Qwen/Qwen4-35B-A3B-FP8` (Official FP8, `57 GiB` on disk):** Keeps all dense, attention, GDN, hyper-connection, shared-expert, and readout projections in BF16, with `128×128` block-FP8 (`F8_E4M3` + `F32` `weight_scale_inv`) routed experts and scalar-FP8 sharded PLE tables. Packed in parallel across 16 CPU threads into Fleet v2's `sm_103a` `Fp8Experts` layout (`11.6 s` load, `64.2 GiB` VRAM at `32k` context / `16` streams).
- **Zero-asset tokenizer compat:** `zig/src/server/hf_text_files.zig` automatically loads `tokenizer-compat/{tokenizer.json,chat_template.jinja}` bundled inside the official Qwen4 checkpoints.

---

## 2. Reproducible Launch Recipes (`1× GB300`, Zero Overrides)

```bash
# Full unquantized BF16 (94.2 GiB VRAM, 13.1s load)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen4-35B-A3B \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16

# Official 128x128 FP8 routed experts + BF16 dense (64.2 GiB VRAM, 11.6s load)
CUDA_VISIBLE_DEVICES=1 ./tensorfold-native serve /models/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 16
```

### Registered Escape-Hatch Flags (Both Default `1` on CUDA)

- `TF_QWEN4_FAST_BF16=0`: Restores the reference scalar BF16 projection kernel and disables Qwen4 4-warp split-K SwiGLU expert dispatch.
- `TF_QWEN4_GRAPHS=0`: Disables the 16-entry repeat-gated single-token decode CUDA Graph LRU (100% SHA-256 bit-exact with `=1`).

---

## 3. Verified GB300 Receipts (`1× GB300`, Greedy `temperature=0`, `max_tokens=256`)

| Model | Load / VRAM (`32k`, `16` streams) | C1 Code | C1 Chat | C1 Math | C2 Agg | C4 Agg | C8 Agg | C16 Agg | Parity (`Graphs=1 == Graphs=0 == repeat`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`Qwen/Qwen4-35B-A3B`** *(Full BF16)* | `13.1 s` / `94.2 GiB` | **`178.71`** *(peak `180.07`)* | **`170.22`** *(warm `173.42`)* | **`166.27`** | **`252.52`** (`129.8` med) | **`425.62`** (`106.4` med) | **`634.87`** (`79.4` med) | **`899.63`** *(peak **`901.21`**, `56.3` med)* | **100% SHA-256 exact** (`5fc894c91c2adf65` / `b02cae62624cad3b`, repeat `07a7423f5f958904`) |
| **`Qwen/Qwen4-35B-A3B-FP8`** *(Official FP8)* | `11.6 s` / `64.2 GiB` | **`190.00`** *(peak `191.51`)* | **`180.83`** *(warm `185.23`)* | **`177.32`** | **`262.39`** (`131.3` med) | **`445.84`** *(peak `462.14`)* | **`647.99`** (`81.0` med) | **`890.08`** *(peak **`893.88`**, `55.7` med)* | **100% SHA-256 exact** (`6a1b8c72089c32ca` / `b6c8f3aaa65aea82`, repeat `bad76890a49cd483`) |

---

## 4. Optimization Progression (`1× GB300`, `6.5× – 7.7×` End-to-End Speedup)

| Stage | What Changed | BF16 C1 Code | BF16 C16 Agg | FP8 C1 Code | FP8 C16 Agg |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Baseline Bring-Up** | Native safetensors BF16/FP8 routed experts + stock scalar Qwen4 projections | `27.7` | `122.4` | `24.8` | `119.6` |
| **Phase 1: Fast BF16 & Routing** | Vectorized `uint4` BF16 GEMV + `cuBLASLt` Tensor Core GEMM + `tf_qwen4_pack_cols` + 32-thread warp-parallel `q4_route` + batched host `embed`/PLE writes | `96.3` (`3.48×`) | `454.3` (`3.71×`) | `99.1` (`4.00×`) | `473.6` (`3.96×`) |
| **Phase 2: Zero-Copy State & Batched GDN** | Zero-copy `current_slot` ping-pong (`~2 GB/step` state copies eliminated at C16) + batched 16-stream `tf_qwen4_gdn_step1_batch` (`float4` state + fused conv save) + `tf_qwen4_save_conv` + `cuMemsetD32Async` QSA pos | `99.6` (`3.60×`) | `586.5` (`4.79×`) | `102.6` (`4.14×`) | `607.2` (`5.08×`) |
| **Phase 3: Small-N GEMV + Graphs + Argmax** | 256-thread cooperative `tf_qwen4_bf16_gemv_small` (13× faster HC/router GEMVs) + zero-copy `rows==1` `pack()` + 1024-thread batched greedy `argmax` + 16-entry repeat-gated decode CUDA Graph LRU | `127.7` (`4.61×`) | `820.1` (`6.70×`) | `159.5` (`6.43×`) | `864.9` (`7.23×`) |
| **Phase 3.5: 4-Warp Split-K SwiGLU** | 4-warp in-CTA Split-K SwiGLU (`tf_fp8_expert_fast_up_sk4` + `tf_bf16_experts_swiglu_sk4`, scoped strictly to Qwen4) cutting `K=2048` expert latency ~3.5× | **`178.7`** (`180.1` pk, **`6.5×`**) | **`899.6`** (`901.2` pk, **`7.4×`**) | **`190.0`** (`191.5` pk, **`7.7×`**) | **`890.1`** (`893.9` pk, **`7.5×`**) |
