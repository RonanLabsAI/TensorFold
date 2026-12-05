# DeepSeek-V4.1-Flash-1017 (`552B` MoE + Engram) — GB300 (`sm_103`) Preparation Guide

> **Status:** Host asset generation & checkpoint audit **verified**; full `sm_103` GPU serving requires downloading a TensorFold-compatible EXL3 checkpoint plus compiling external Triton AOT kernels (`sigs.json` → `aot/` + `rope.bin`) for `sm_103`.
> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0).

---

## 1. Why the Official FP8/FP4 Checkpoint Needs an EXL3 TensorFold Checkpoint

The official `deepseek-ai/DeepSeek-V4.1-Flash-1017` checkpoint uses mixed FP8/FP4 (`quant_method: "fp8"`, `weight_block_size: [32, 32]`, `scale_fmt: "ue8m0"`, `expert_dtype: "fp4"`). TensorFold's experimental `deepseek_v41` CUDA runtime (`zig build dsv41-serve`) serves **EXL3 TensorFold-layout checkpoints** rather than the raw mixed FP8/FP4 weights.

Two verified TensorFold-layout EXL3 checkpoints are available on Hugging Face:

| Checkpoint | Revision | Size | Files | GB300 Placement |
| :--- | :--- | ---: | ---: | :--- |
| `object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold` | `5f4cf4b55d94` | **198.9 GB** | 389 | Fits on **1× GB300** (265 GiB) or **2× GB300 TP=2** |
| `LakyFx/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw-TensorFold` | `56d0337162e8` | **701.0 GB** | 92 | Requires 4-GPU heterogeneous split (2× GB300 + 2× RTX PRO 6000) |

The `2.7bpw` checkpoint (`198.9 GB`) is the recommended first GB300 bring-up target because it fits comfortably inside a single GB300's HBM3e or across `2× GB300` over RoCE v2 with abundant KV-cache headroom.

---

## 2. Verified CPU Asset Generation & Host Tests

Both host asset test suites pass cleanly on this branch:

```bash
zig build dsv41-assets
zig build test-dsv41-assets-host test-dsv41-token-map
```

Generating `engram-token-map.bin` directly from `deepseek-ai/DeepSeek-V4.1-Flash-1017`:

```bash
./zig-out/bin/tf-dsv41-token-map \
  --tokenizer /path/to/DeepSeek-V4.1-Flash-1017/tokenizer.json \
  --config /path/to/DeepSeek-V4.1-Flash-1017/config.json \
  --output /path/to/dsv41-assets/engram-token-map.bin
```

**Verified output receipt:**

| Field | Value |
| :--- | :--- |
| Format | `DSENGR01` (`517,680` bytes) |
| Raw vocab → Compressed Engram keys | `129,280` → `99,092` |
| Engram layers | `2` (`layer_id: 1` with `384,006,168` rows; `layer_id: 14` with `384,016,682` rows) |
| `tokenizer.json` SHA-256 | `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` |
| `config.json` SHA-256 | `8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879` |
| `engram-token-map.bin` SHA-256 | `b9a7cf9d341f5daf8fc435dbc36153bf4b28c1b8075be20de30d0556fb910511` |

---

## 3. Exact Remaining Steps to Run DeepSeek-V4.1-Flash on GB300 (`sm_103`)

1. **Download the TensorFold EXL3 checkpoint (`198.9 GB`):**
   ```bash
   hf download object-oriented-architects/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-TensorFold \
     --revision 5f4cf4b55d94 --local-dir /path/to/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw
   ```
2. **Patch `zig/build/dsv41_images.zig` for `sm_103`:**
   Lines 26–27 of `zig/build/dsv41_images.zig` currently hardcode `"121"` when invoking `cuda_build.fatbin(...)`. Pass the configured `-Dsm` list (e.g. `"103,120"`) instead of `"121"`.
3. **Compile external Triton AOT kernels + `rope.bin` for `sm_103`:**
   - Generate `sigs.json` using the external Triton reference tools for `sm_103`.
   - Enumerate required specializations via TensorFold's symbolic CPU planner:
     ```bash
     ./zig-out/bin/tf-dsv41-assets aot-needs /path/to/dsv41-assets/sigs.json /path/to/dsv41-assets/needs.json
     ```
   - Compile `needs.json` into `TF_DSV41_ASSETS/aot/` for `sm_103` and generate `TF_DSV41_ASSETS/rope.bin` covering `context + 2048`.
4. **Build and launch standalone `tensorfold-dsv41` + `tf-dsv41`:**
   ```bash
   zig build dsv41-serve -Doptimize=ReleaseSafe -Dnvcc=/usr/local/cuda/bin/nvcc \
     -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc -Dsm=103
   ```
   Point `TF_DSV41_ASSETS` to the directory containing `{rope.bin, engram-token-map.bin, aot/}` and serve on `1× GB300` or `2× GB300` over RoCE v2.
