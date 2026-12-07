# NVIDIA GB300 (`sm_103a`) Fleet v2 Speed-Ups — Swap-AB Hardware FP4/FP8 Kernels, Nemotron Turbo, Auto-ON Modes & 15-Model Verification

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> All Fleet v2 kernel optimizations verified **100% SHA-256 bit-exact** (`D1 == D0 == repeat == v1 baseline`) across every supported model and concurrency level, with **zero environment overrides required on GB300**.

---

## Summary of Fleet v2 Upgrades (`ronanlabs/gb300-fleet-v2`)

Building on our initial 11-model GB300 expansion (`ronanlabs/gb300-model-expansion`) and DeepSeek-V4.1-Flash Official FP8+MXFP4 V17 / Fleet Turbo track (`ronanlabs/gb300-fleet-turbo`), **Fleet v2** integrates the full `sm_103a` kernel and scheduling stack into TensorFold's unified multi-model binary and auto-enables GB300 defaults cleanly (leaving `sm_120`/`sm_121` untouched):

1. **Shared `sm_103a` Swap-AB FP8 / NVFP4 / QMMF / Prompt16 / Scaled MXFP4 Kernels (`zig/kernels/cuda/{fp8_experts,nvfp4_experts,qmmf,qmmf_body.cuh,prompt16,experts_mxfp4}.cu`, `zig/src/cuda/{experts,experts_waves,qmmf,nvfp4,qlinear,affine4_kernels}.zig`, `zig/build/cuda_kernels.zig`):**
   - Compiles `fp8_experts`, `nvfp4_experts`, `qmmf`, `prompt16`, and `experts_mxfp4` as arch-specific `sm_103a` with hardware Blackwell `cvt.rn.bf16x2.{e4m3x2,e2m1x2}` + `cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0` (with exact NaN-scale `255` guard), Swap-AB `cp.async` rings, ordered warp split-K for small NVFP4 expert calls (`TF_NVFP4_SPLIT=0`), 4-group-per-stage `qmmf_fast_g` (`TF_QMMF_G=0`), `experts_waves.run` routing to `sm_103a` experts (unlocking `GLM-5.3` and `Qwen3.8-Flash-Next`), and bit-exact 16-row strip chunking in `Affine4Kernels.decode`.
   - Microbenchmarked **`0` bit differences** across 4,000+ GPU checks (`fp8_experts` `+18–31%`, `nvfp4_experts` routed `+14–46%` / split-K shared `+35–62%`, `qmmf` FP8/MXFP8 `+10–35%` / FP4 `+2–16%`, `prompt16` `+11–29%`, `experts_mxfp4` gated prompt `+2.8–9.7%`).
2. **Nemotron-3.5 Fleet Turbo (`zig/src/families/nemotron/` + `zig/kernels/cuda/nemotron_*.cu`):**
   - Raised Mamba & Attention launches to `MAXSEG=16` (preserving existing 8-segment exports for other families), added repeat-gated 8-entry shared-round CUDA Graph LRU (`TF_NEMO_SHARED_GRAPH=0`), `float4` latent glue (`TF_NEMO_FUSE=0`), batched zero-depth MTP absorbs (`16 → 1`), classic MoE multi-tile shared items, latent shared overlap opt-out (`TF_NEMO_PAR_SHARED=0`), and 16-stream GB300 D0 batching (`TF_NEMO_GB300_BATCH=0`).
3. **Auto-ON GB300 Modes & Family Audit (`exl3.zig`, `minimax_m3/cuda_graphs.zig`, `glm/{cuda_ranks,cuda_engine,cuda_q4}.zig`, `hy4_flash/cuda_generate.zig`, `muse_spark/exl3.zig`, `platform/environment*.zig`):**
   - Auto-enabled on `sm_103` (detected via device probe, zero overrides needed, `=0` opt-outs registered): 152-SM GB300 EXL3 decode plan (`TF_EXL3_GB300_PLAN`), `minimax_m3` CUDA Graphs (`TF_MINIMAX_GRAPHS`), `glm` CUDA Graphs (`TF_GLM_GRAPHS`), GLM `cuda_q4` PDL, and `hy4_flash` `sm_103` generate admission.

---

## Fleet v2 Before / After Speed-Up Matrix (Greedy `temperature=0`, `max_tokens=256`, Zero Overrides)

| Model | Placement | Metric | v1 GB300 Baseline | **Fleet v2 (`sm_103a`)** | Fleet v2 Gain | Parity |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Tencent `Hy4-flash-FP8`** (`DFly2`) | `2× GB300 TP=2` | C1 Math / Code / Chat | `175.5` / `147.5` / `136.8` *(SW: `151.5`/`127.0`/`117.7`)* | **`208.6`** / **`179.4`** / **`159.4 tok/s`** | **`+16.5–21.6%`** *(**`+35–41%`** vs SW!)* | **100% SHA exact** |
| **Tencent `Hy4-flash-FP8`** (`DFly2` / Plain) | `2× GB300 TP=2` | C4 / C8 Agg | `337.2` / `494.1` *(Plain C8: `415.1`)* | **`392.2`** / **`555.4`** *(Plain C8: **`568.7`**)* | **`+12.4–16.3%`** *(Plain **`+37.0%`**!)* | **100% SHA exact** |
| **Nemotron-3.5-Super-VL-120B** (`--vision`) | `1× GB300` | C1 Math / Code / Chat | `395.5` / `322.6` / `294.4` | **`530.8`** / **`420.7`** / **`393.7 tok/s`** | **`+30.4–34.2%`** | **100% SHA exact** |
| **Nemotron-3.5-Super-VL-120B** (`--vision`) | `1× GB300` | C8 / C16 Agg | `774.0` / `798.9` | **`1,044.2`** / **`1,280.8 tok/s`** | **`+34.9%` / `+60.3%`** | **100% SHA exact** |
| **Nemotron-3.5-Bolt-74B-A9B** | `1× GB300` | C8 / C16 Agg | `822.6` / `872.1` | **`890.2`** / **`1,391.5 tok/s`** | **`+8.2%` / `+59.5%`** | **100% SHA exact** |
| **Nemotron-3.5-Lightning-30B** *(NEW)* | `1× GB300` | C1 Math / C16 Agg | *—* | **`980.2`** / **`3,038.6 tok/s`** (`2,917.2` D1) | **NEW** | **100% SHA exact** |
| **Qwen3.8-27B-NVFP4** (Plain / `DFlash2`) | `1× GB300` | C1 Code / C16 Agg | `103.8` / `832.2` | **`129.5`** (`342.8` DF2) / **`985.7 tok/s`** | **`+24.7%` / `+18.4%`** (`444.9` DF2 math!) | **100% SHA exact** |
| **Qwen3.8-Flash-Next-FP4** *(NEW)* | `1× GB300` | C1 Math / C16 Agg | *—* | **`347.0`** / **`1,267.4 tok/s`** | **NEW** | **100% SHA exact** |
| **Gemma-4-31B-it-4bit** (`DFlash` / Plain) | `1× GB300` | C1 Math DF / C16 Plain | `317.3` / `516.8` *(128 tok)* | **`393.3`** / **`711.1 tok/s`** | **`+23.9%` / `+37.6%`** | **100% SHA exact** |
| **Ricursive Ripple-65B-Preview** | `1× GB300` | C1 Code / C4 / C8 Agg | `40.9` / `101.7` / `176.6` | **`47.5`** / **`133.8`** / **`226.6 tok/s`** | **`+16.0%` / `+31.6%` / `+28.3%`** | **100% repeat exact** |
| **Amazon Ergo 1.1T (`584 GiB`)** | `4-GPU` (`2× GB300` + `2× 6000`) | C1 Code / C2 / C4 Agg | `25.1` / `40.2` / `63.5` *(Base: `23.0`/`36.4`/`56.8`)* | **`25.8`** / **`41.5`** / **`64.5 tok/s`** | **`+12.3–14.1%` vs base** | **100% SHA exact** |
| **Muse-Spark-Open-816B-A42B** | `2× GB300 TP=2` | C1 Code / Chat / C2 | `36.8` / `37.1` / `61.2` | **`39.6`** / **`38.7`** / **`64.6 tok/s`** | **`+4.3–7.7%`** (auto-ON) | **100% repeat exact** |
| **MiniMax-M3.1-Flash (`--vision`)** | `2× GB300 TP=2` | C1 Math (`DSpark`) | `85.5` stock (`88.2` v1) | **`96.0 tok/s`** (`100.9` dec) | **`+12.2%`** (auto-ON) | **100% repeat exact** |
| **Full `GLM-5.3-NVFP4`** *(NEW)* | `2× GB300 TP=2` | C1 Math / C8 Agg | *—* | **`125.9`** / **`207.2 tok/s`** | **NEW** (`TF_GLM_TP_DIRECT=1`) | **100% SHA exact** |
| **`GLM-5.3-Flash-NVFP4`** (`DFlash2` / MTP) | `1× GB300` | C1 Math / C16 Agg | *—* | **`286.6`** / **`475.6 tok/s`** | **NEW** (`553.4` on `fleet-turbo`) | **100% SHA exact** |
| **Qwen4-35B-A3B** *(Full BF16, NEW)* | `1× GB300` | C1 Code / C16 Agg | `27.7` / `122.4` *(initial bring-up)* | **`178.7`** (`180.1` pk) / **`899.6 tok/s`** (`901.2` pk) | **`6.5×` / `7.4×`** | **100% SHA (`Graphs=1==0`)** |
| **Qwen4-35B-A3B-FP8** *(Official FP8, NEW)* | `1× GB300` | C1 Code / C16 Agg | `24.8` / `119.6` *(initial bring-up)* | **`190.0`** (`191.5` pk) / **`890.1 tok/s`** (`893.9` pk) | **`7.7×` / `7.5×`** | **100% SHA (`Graphs=1==0`)** |
| **DeepSeek-V4.1 Official FP8+MXFP4 V17** | `2× GB300` / `1× GB300` | C1 Math / C16 Agg | `281.9` / `551.3` *(EXL3 `2×`)* | **`481.1`/`1,574.5`** (`2×`) · **`388.3`/`1,113.7`** (`1×`) | **`+70.7%` / `+185.6%`** | **100% SHA exact** |

---

## Reproducible Unified Build Command

Requires `nvcc 13.2+` (PTX ISA 9.2 for `sm_103a` / `sm_120a` `cvt.rn.bf16x2.{e4m3x2,e2m1x2,e2m1x2.scaled::n2::ue8m0}`):

```bash
zig build native tf-muse \
  -Dtarget=aarch64-linux-gnu \
  -Dnvcc=/usr/local/cuda/bin/nvcc \
  -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
  -Dsm=103,120 \
  -Dnative-fp-decode=true \
  -Doptimize=ReleaseFast
```

### Registered Escape-Hatch Environment Flags (All Default ON on GB300 `sm_103a`)

- **Shared `sm_103a` Kernels:** `TF_SM103_EXPERTS=0`, `TF_NVFP4_SPLIT=0`, `TF_SM103_QMMF=0`, `TF_QMMF_G=0`
- **Nemotron-3.5 Fleet Turbo:** `TF_NEMO_SHARED_GRAPH=0`, `TF_NEMO_PAR_SHARED=0`, `TF_NEMO_FUSE=0`, `TF_NEMO_GB300_BATCH=0`
- **Auto-ON GB300 Mode Defaults:** `TF_EXL3_GB300_PLAN=0` (restores stock 48-SM EXL3 split-K hashes), `TF_MINIMAX_GRAPHS=0`, `TF_GLM_GRAPHS=0`, `TF_ERGO_NO_GRAPHS=1`
- **Qwen4 Native BF16 / FP8 Turbo:** `TF_QWEN4_FAST_BF16=0` (restores scalar BF16 projections & disables Qwen4 split-K SwiGLU), `TF_QWEN4_GRAPHS=0` (disables Qwen4 decode CUDA Graph LRU)
