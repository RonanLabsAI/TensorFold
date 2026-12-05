# NVIDIA GB300 (`sm_103a`) Inference Speed-Ups — Native FP8/FP4 Hardware Decode, Dual-HCA RoCE Mailbox, and CUDA Graphs

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by **RonanLabs**.
> All speed-up runs verified **100% SHA-256 bit-exact** against same-commit software baselines across every prompt and concurrency level.

---

## Summary

Following our 10-model NVIDIA GB300 (`sm_103`) expansion sprint, we implemented and scientifically A/B-benchmarked a unified GB300 speed-up stack targeting both **FP8/FP4 Blackwell hardware decode** (`-Dnative-fp-decode=true`, compiling native FP units for `sm_103a` / `sm_120a` with PTX ISA 9.2 `cvt.rn.bf16x2.e4m3x2` / `cvt.rn.bf16x2.e2m1x2`) and **Amazon Ergo 1.1T** 4-GPU pipeline latency:

1. **Tencent `Hy4-flash-FP8` (`267.4 GiB`, `2× GB300 TP=2`, built-in 5-layer `DFly2`):**
   - Enabling Blackwell `sm_103a` hardware FP8 pair decode (`-Dnative-fp-decode=true`) in `fp8_experts.cu` delivers a **+15.8% to +20.6% end-to-end speedup** over the identical commit compiled with software FP8 unpacking — with **100% SHA-256 bit-exact parity** on every prompt:
     - **C1 Math:** `151.52` → **`175.46 tok/s`** (**+15.8%**, **`4.36×`** vs upstream `2× GB10`)
     - **C1 Code:** `127.02` → **`147.54 tok/s`** (**+16.2%**)
     - **C1 Chat:** `117.67` → **`136.82 tok/s`** (**+16.3%**)
     - **C4 Concurrent:** `279.73` → **`337.23 tok/s agg`** (**+20.6%**)
     - **C8 Concurrent:** `415.10` → **`494.10 tok/s agg`** (**+19.0%**)
2. **Amazon Ergo 1.1T (`584 GiB` MXFP4, all 4 GPUs: `2× GB300` + `2× RTX PRO 6000`):**
   - Stacking **`Split52`** (`TF_ERGO_TAIL_FROM=52`: 52 layers on GB300 HBM3e + 12 layers on RTX PRO 6000 GDDR7), **hardware MXFP4 decode** (`experts_mxfp4.cu` `cvt.rn.bf16x2.e2m1x2`), **zero-copy Dual-HCA RoCE RDMA mailbox all-gather** on BOTH head and tail (replacing all 128 NCCL AllReduces/token for decode `<= 1 MiB`), and **CUDA Graph capture/replay** on both head and tail delivers **+8.7% to +11.9%** with **100% SHA-256 bit-exact parity**:
     - **C1 Code:** `22.99` → **`25.10 tok/s`** (`25.8` decode, **+9.2%**)
     - **C1 Chat:** `20.30` → **`22.06 tok/s`** (**+8.7%**; warm repeat `21.12` → **`23.04 tok/s`** / `23.5` decode, **+9.1%**)
     - **C1 Math:** `19.95` → **`21.77 tok/s`** (**+9.1%**)
     - **C2 Concurrent:** `36.40` → **`40.24 tok/s agg`** (**+10.5%**)
     - **C4 Concurrent:** `56.78` → **`63.54 tok/s agg`** (**+11.9%**)
3. **NVFP4 Models on `1× GB300` (`sm_103a`, `8 TB/s` HBM3e):**
   - Same-commit A/B confirms **100% SHA-256 bit-exact parity** and clean modest gains at higher batch sizes where INT/ALU unpack begins to matter (**`Qwen3.8-27B-NVFP4` C16:** `825.57` → **`832.22 tok/s`** **+0.8%**; **`Nemotron-3.5-Super-VL-120B` C8:** `757.67` → **`774.00 tok/s`** **+2.2%**; C1 decode remains HBM3e-bandwidth-bound).
4. **152-SM GB300 EXL3 Tuning (`TF_EXL3_GB300_PLAN=1`, `TF_EXL3_EXPERT_GKS`, `TF_EXL3_EXPERT_DKS`) & Native Zig `DeepSeek-V4.1` (`2× GB300 TP=2`):**
   - Stock EXL3 `plan(k, n, blocks=192, min_tiles=8)` was sized for 48-SM GB10 (`nb < 64 -> wk=4`). On 152-SM GB300 (`3.17×` more SMs), `TF_EXL3_GB300_PLAN=1` speeds up narrow/mid-width EXL3 linears by **`1.21–1.41×`** (`wo_a 4096×1024`: `21.2 -> 15.0 µs`, `wkv 5120×512`: `22.1 -> 17.0 µs`, `wq_a 5120×1280`: `23.2 -> 19.1 µs`), improving all three EXL3 flagship models on `2× GB300 TP=2`:
     - **DeepSeek-V4.1-Flash-1017 (`552B` MoE + Engram + `DSpark`):** Scaling `1× GB300` → `2× GB300 TP=2` + Pure Native Zig (`tensorfold-native` + `tf-dsv41-lanes`, `sm_103` AOT kit, dual-rail RoCE RDMA writes) + `TF_EXL3_GB300_PLAN=1` delivers **`281.92 tok/s` C1 Math** (**+31.5%** vs 1×), **`238.63 tok/s` C1 Code** (**+30.6%**), **`181.25 tok/s` C1 Chat repeat** (**+29.6%**), **`381.61 tok/s` C4** (**+45.8%**), **`505.40 tok/s` C8**, **`551.33 tok/s` C16**, **`0.445 s` 1.7k Prefill** (**`2.67×` faster**), and **`11.7 s` warm model load** (**`3.8×` faster** than Python).
     - **MiniMax-M3.1-Flash (`EXL3 3.06bpw` + `DSpark` + Vision):** `TF_EXL3_GB300_PLAN=1 TF_MINIMAX_GRAPHS=1` lifts C1 Code **`94.98 → 99.10 tok/s`** (**+4.3%**), C1 Chat **`79.52 → 83.07 tok/s`** (`84.76` repeat, **+4.5–6.6%**), C1 Math **`85.50 → 88.23 tok/s`** (**+3.2%**; **`95.66 tok/s`** / **+11.9%** with `GKS=8, DKS=2`), and **`164.74 tok/s` C4**.
     - **Muse-Spark-Open-816B-A42B (`EXL3 1.8bpw`, plain decode):** `TF_EXL3_GB300_PLAN=1 TF_EXL3_EXPERT_GKS=8 TF_EXL3_EXPERT_DKS=4` lifts warm C1 Chat **`40.98 → 41.93 tok/s`** (**+2.3%**) and cold C1 Chat **`37.10 → 37.98 tok/s`** (**+2.4%**), while confirming higher expert split-K (`GKS/DKS`) trades off multi-row C4 batch throughput (`107.37 → 97.12 tok/s`)—keeping those overrides opt-in.

---

## Why FP8 Jumps +16–21% While NVFP4 Moves +1–2% on GB300

On GB300's **8 TB/s HBM3e**, single-stream NVFP4 decode is almost completely memory-bandwidth-bound (4 bits/weight keeps ALU utilization low enough that software nibble unpack hides behind HBM3e loads). In contrast:

- **`Hy4-flash-FP8`** loads **2× more bytes per weight** (8-bit E4M3) AND runs 5-layer `DFly2` speculative verification (`6` tokens/round across 512 routed LatentMoE experts), pushing decode into an ALU-heavy regime where software bit-field E4M3 unpacking throttles warp throughput. Replacing it with Blackwell's single-instruction **`cvt.rn.bf16x2.e4m3x2`** (`sm_103a`) removes the ALU bottleneck immediately (+15.8% to +20.6% end-to-end, zero accuracy drift).
- **Amazon Ergo 1.1T** (`64` layers across `4` GPUs / `2` workstations) spends ~70% of step time in inter-node collectives and eager kernel launch overhead rather than HBM3e bandwidth. Replacing 128 NCCL AllReduces/token with TensorFold's **CUDA-graph-capturable dual-HCA RoCE RDMA mailbox** (`roce_gather` + `tf_ergo_sum_ranks2_f32`) plus **per-shape decode CUDA Graphs** on both the `2× GB300` head and `2× RTX PRO 6000` tail yields a clean **+9.2% to +11.9%** speedup with **100% bit-exact SHA-256 parity**.

---

## Same-Commit A/B Benchmark Tables (Greedy `temperature=0`, `max_tokens=256`)

### 1. Tencent `Hy4-flash-FP8` (`267.4 GiB`, `2× GB300 TP=2`, `DFly2`, Dual-Rail RoCE v2)

| Workload | Same-Commit SW FP8 | Hardware FP8 (`-Dnative-fp-decode`, `sm_103a`) | Delta | SHA-256 Parity (16-hex) |
| :--- | ---: | ---: | ---: | :--- |
| **C1 Code** | `127.02 tok/s` | **`147.54 tok/s`** | **+16.2%** | `67ef9378f940bcde` (exact) |
| **C1 Chat** | `117.67 tok/s` | **`136.82 tok/s`** | **+16.3%** | `f77bfe1aa763fe99` (exact) |
| **C1 Math** | `151.52 tok/s` | **`175.46 tok/s`** | **+15.8%** | `04d7352c0444ac8d` (exact) |
| **C2 Concurrent** | `173.14 tok/s agg` | **`194.63 tok/s agg`** (`98.2` med) | **+12.4%** | Exact |
| **C4 Concurrent** | `279.73 tok/s agg` | **`337.23 tok/s agg`** (`89.7` med) | **+20.6%** | Exact |
| **C8 Concurrent** | `415.10 tok/s agg` | **`494.10 tok/s agg`** (`64.5` med) | **+19.0%** | Exact |

### 2. Amazon Ergo 1.1T (`584 GiB` MXFP4, `2× GB300` + `2× RTX PRO 6000`, Dual-Rail RoCE v2)

| Workload | Baseline (`Split48`, NCCL, Eager, SW FP4) | `Split52` Only | **Fast Stack (`Split52` + Native FP4 + RoCE Mailbox + CUDA Graphs)** | Speedup vs Baseline | SHA-256 Parity (16-hex) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **C1 Code** | `22.99 tok/s` (`23.7` dec) | `23.38 tok/s` | **`25.10 tok/s`** (`25.8` dec) | **+9.2%** | `c77e3888c33a49a7` (exact) |
| **C1 Chat** | `20.30 tok/s` | `20.56 tok/s` | **`22.06 tok/s`** (`22.5` dec) | **+8.7%** | `985d2cfa875292de` (exact) |
| **C1 Chat Repeat** | `21.12 tok/s` (`21.6` dec) | `21.43 tok/s` | **`23.04 tok/s`** (`23.5` dec) | **+9.1%** | `985d2cfa875292de` (exact) |
| **C1 Math** | `19.95 tok/s` | `20.25 tok/s` | **`21.77 tok/s`** (`22.2` dec) | **+9.1%** | `86fb839f45f6ff9c` (exact) |
| **C2 Concurrent** | `36.40 tok/s agg` | `37.30 tok/s agg` | **`40.24 tok/s agg`** (`20.2` med) | **+10.5%** | `759db8578fed` / `75036d89cf4c` (exact) |
| **C4 Concurrent** | `56.78 tok/s agg` | `58.57 tok/s agg` | **`63.54 tok/s agg`** (`15.9` med) | **+11.9%** | All 4 streams exact |

### 3. Single-GPU NVFP4 Models on `1× NVIDIA GB300` (`sm_103a`)

| Model | Workload | Same-Commit SW FP4 | Hardware FP4 (`-Dnative-fp-decode`) | Delta | SHA-256 Parity |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Nemotron-3.5-Super-VL-120B** (`--vision`) | C1 Math | `395.91 tok/s` | `395.50 tok/s` | `-0.1%` (HBM3e-bound) | `ad8efb1e75e13380` (exact) |
| **Nemotron-3.5-Super-VL-120B** (`--vision`) | C8 Agg | `757.67 tok/s` | **`774.00 tok/s`** | **+2.2%** | Exact |
| **Qwen3.8-27B-NVFP4** | C1 Code | `103.25 tok/s` | **`103.80 tok/s`** | **+0.5%** | `0a35fe75fe97496c` (exact) |
| **Qwen3.8-27B-NVFP4** | C16 Agg | `825.57 tok/s` | **`832.22 tok/s`** | **+0.8%** | Exact |
| **Ripple-65B-Preview-NVFP4** | C1 Code / C8 Agg | `40.88` / `176.20 tok/s` | `40.40` / **`176.62 tok/s`** | `+0.2%` at C8 | Repeat deterministic |

### 4. 152-SM GB300 EXL3 Tuning & Native Zig `DeepSeek-V4.1` (`2× GB300 TP=2`, Dual-Rail RoCE v2)

| Model | Workload | Baseline (`2× GB300` Stock) | **Tuned (`GB300` 152-SM Plan / Native Zig / Graphs)** | Delta | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **DeepSeek-V4.1-Flash-1017** | C1 Math (`7^100 mod 13`) | `248.76 tok/s` (Py TP=2) | **`281.92 tok/s`** (Native Zig + `GB300_PLAN=1`) | **+13.3%** (+31.5% vs 1×) | `11.7 s` warm load (`3.8×` faster) |
| **DeepSeek-V4.1-Flash-1017** | Prefill 1.7k (`1,664` in) | `0.795 s` (Py TP=2) | **`0.445 s`** (Native Zig) | **1.79×** (`2.67×` vs 1×) | SHA `698d412a5d0f4937` bit-exact |
| **DeepSeek-V4.1-Flash-1017** | C4 / C8 / C16 Agg | `353.5` / `450.5` / `531.9` | **`381.6`** / **`505.4`** / **`551.3 tok/s`** | **+8.0% / +12.2% / +3.6%** | `34.48` min/med/max at C16 |
| **MiniMax-M3.1-Flash** (`--vision`) | C1 Code / Chat / Math | `94.98` / `79.52` / `85.50` | **`99.10`** / **`83.07`** (`84.8` rep) / **`88.23`** (`95.7` G8D2) | **+4.3% / +4.5% / +3.2–11.9%** | `TF_EXL3_GB300_PLAN=1 TF_MINIMAX_GRAPHS=1` |
| **Muse-Spark-816B-A42B** | C1 Chat (cold / warm) | `37.10` / `40.98 tok/s` | **`37.98`** / **`41.93 tok/s`** | **+2.4% / +2.3%** | `TF_EXL3_GB300_PLAN=1 GKS=8 DKS=4` (opt-in) |

---

## Reproducible Build Command

Requires `nvcc 13.2+` (PTX ISA 9.2 for `sm_103a` / `sm_120a` `cvt.rn.bf16x2.{e4m3x2,e2m1x2}`):

```bash
zig build native \
  -Dtarget=aarch64-linux-gnu \
  -Dnvcc=/usr/local/cuda/bin/nvcc \
  -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
  -Dsm=103,120 \
  -Dnative-fp-decode=true
```

### Code Changes Included

- `zig/kernels/cuda/experts_mxfp4.cu` & `zig/build/cuda_kernels.zig`: Hardware `tf_common::e2m1x2` (`cvt.rn.bf16x2.e2m1x2`) path in `experts_mxfp4` when `-Dnative-fp-decode=true` is enabled.
- `zig/kernels/cuda/ergo.cu` & `zig/src/families/ergo/kernels.zig`: `tf_ergo_sum_ranks2_f32` post-gather rank-fold kernel.
- `zig/src/families/ergo/{native.zig,tail.zig,forward.zig}`: Zero-copy dual-HCA RoCE RDMA mailbox all-gather (`<= 1 MiB`) + per-shape CUDA Graph capture/replay cache on both GB300 head and RTX PRO 6000 tail (`TF_ERGO_NO_GRAPHS=1` escape hatch registered in `zig/src/platform/environment.zig`).
- `zig/src/cuda/exl3.zig`, `zig/src/cuda/exl3_experts.zig`, `zig/src/families/muse_spark/exl3.zig`, `zig/src/platform/environment*.zig`: Opt-in 152-SM GB300 EXL3 decode linear plan (`TF_EXL3_GB300_PLAN=1`) and routed EXL3 expert split-K overrides (`TF_EXL3_EXPERT_GKS`, `TF_EXL3_EXPERT_DKS`), preserving Muse-Spark's 4-warp fused `qkvg` launch while scaling split-K for 152 SMs.
