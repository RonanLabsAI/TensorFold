# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (NVIDIA GB300 — `TP=2` & Single-Station `TP=1`)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **NVIDIA DGX Station GB300** — supporting both **2× GB300 (`TP=2`, dual-rail RoCE v2 RDMA)** and **1× GB300 single-station (`TP=1`, zero RDMA, zero NCCL, Grace NVLink-C2C pinned zero-copy per-expert cold split)**.

## Architecture & Kernel Summary (V12)

- **Bit-Exact Token-Split Swap-AB MXFP4 Grouped MoE & Dynamic Grace Hot-Expert Swap (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/{mxfp4_experts,weights}.zig`):**
  - V12 token-tile swap-AB kernels (`gu_tk`/`dn_tk` + NVLink-C2C `*_split`, 1 CTA per `(expert, 8-token tile)` with CTA-shared async activation staging and 16B scale-block loads; `R >= 9` on HBM-only `TP=2`, `R >= 2` on Grace-split `TP=1`, opt-out `TF_DS_MXFP4_V12=0`) eliminate hot-expert serialization and scale-load stalls: **`-23.7%` at `R=16`**, **`-33.5%` at `R=64` (`-6.8 ms/round`)**, **`-36.4%` at `R=96` (`-9.7 ms/round`)**, and **`-38.6%` at `R=128` (`-12.6 ms/round`)** on `TP=2` (`4.63 TB/s` peak on `TP=1`), with **0 bit differences** vs V10/V11.
  - **Dynamic Grace ↔ HBM3e Hot-Expert Swap (`TF_DS_HOT_SWAP=1`, `1× GB300 TP=1`):** piggybacks per-layer usage tracking on `group_decode_split` and in-place NVLink-C2C weight swaps on the combine launch (0 extra kernel launches, 100% CUDA-graph-safe, 100% SHA-256 bit-exact), cutting Grace expert fetches **4×** (`2.66% → 0.66%`).
  - Shared expert (`sh_w1`/`sh_w3`/`swiglu_bf16`/`sh_w2`) overlapped on a dedicated parallel CUDA stream (`rd.par`, `4 MiB` `cublasLt` workspace) concurrently with routed MXFP4 experts, followed by deterministic slot-order combine.
- **GB300-Tuned 8-Slot BF16 RDMA Ring, Size-Aware Rails & 2-Chunk Pipelined Gather (`zig/kernels/cuda/dsv41/rdma_gather.cu`, `zig/src/families/dsv41/{rdma,rdma_seq}.zig`):**
  - 8-slot ring, alternating single-rail writes for small payloads (`<= 256 KiB`, `TF_RDMA_SINGLE_RAIL_BYTES`), 2-chunk pipelined gather (`stage0 → stage1 → collect0 → collect1`) from `640 KiB` (`TF_RDMA_CHUNK=0` opt-out), and `sm_103a` wide-vector block tuning: saves **`-0.92 µs`** (`R=1`) to **`-8.96 µs/gather`** (`R=128`) with **0 mismatches** across 7,920 mapped-ring outputs and 7,200 RoCE loopback gathers.
  - **TP=2 Greedy Head-Gather Argmax Shortcut** (`16 B/row` vs `258 KB/row`) + pinned async `roundArgmax` D2H (`model.zig`), load-cached FP32 router gates (`buildGateF`, guarded by `>= 4 GiB` free VRAM), contiguous 40/40-layer strided-batched `wo_a` BF16 cache, and `TF_DS_DEC_IDX_SPLIT` TP=2 decode indexer column-split.
- **Deterministic `cublasLt` `tcgen05` BF16, Tuned `M <= 8` FP8/BF16 GEMV & Full-Stack Zero-VRAM `cublasLt` MXFP8 (`zig/src/families/dsv41/{cublas,fp8_linear,prompt,round}.zig`, `zig/kernels/cuda/dsv41_fp8.cu`):**
  - Load-time FP8 → BF16 dense/shared/Engram/DSpark + router weight cache (`TF_DS_DENSE_BF16`, auto-enabled when free HBM ≥ 32 GiB) dispatched through a cached **`libcublasLt.so.13`** plan cache (`SPLITK_NUM=1, REDUCTION_SCHEME=NONE` for wide-N & strided-batched `wo_a`; fixed `SPLITK_NUM=4, REDUCTION_SCHEME=COMPUTE_TYPE` for narrow-N/wide-K decode shapes — zero stream-K, zero atomics, 100% bit-exact).
  - Tuned `M <= 8` `m8_fixed` / `m8_stream` GEMV kernels (100% bit-identical across all 48 `(projection, M=1..8)` cases): BF16 LM `head` reaches **`6.057 TB/s`**, FP8 `wq_b` reaches **`3.486 TB/s`**. Opt-in cached BF16 `M <= 8` kernels available via `TF_DS_DENSE_BF16_SMALL=1`.
  - **Full-stack zero-VRAM Blackwell `sm_103a` `cublasLt` MXFP8 Tensor Core path (`TF_DS_DENSE_MXFP8=1`):** dynamically quantizes BF16 activations and packs `VEC32_UE8M0` scales into existing scratch (0 extra VRAM), with **grouped `wo_a` single-launch cuBLASLt** (`161.3 → 18.4 µs`, **8.8× faster**), shared-input activation reuse (`wq_a+wkv`, `sh_w1+sh_w3`), and **`M > 128` MXFP8 prefill** (`wq_b`: `139.5 → 69.0 µs`, **2.0× faster**), with 100% `D0 == D1 == repeat` determinism (`0/1,170` decode row diffs, `0/50` prefill repeat diffs).
- **Fused Half-Bandwidth BF16 RDMA & TP=2 Greedy Head-Gather Argmax Shortcut (`zig/kernels/cuda/dsv41/rdma_gather.cu`, `dsv41_ops.cu`, `zig/src/families/dsv41/{rdma,ops,round,model,lanes}.zig`):**
  - Fused `dsv41_rdma_stage_bf16` + `dsv41_rdma_collect_into_bf16` (`TF_RDMA_BF16=1`, default ON for `fp8_mxfp4` RDMA, opt-out via `TF_RDMA_BF16=0`) eliminates two separate conversion launches per gather (`-1.5` to `-1.8 µs/gather` at `M=1..8`, `0/4,000` wire/output mismatches) while halving all 80 decode RDMA partial payloads per round.
  - **TP=2 Greedy Head-Gather Argmax Shortcut:** for greedy decode rounds (`temperature=0`), each rank computes its 64k-col local `(max_val, local_idx)` (`tf_ds_argmax_val_idx_kernel`) and RDMA-gathers only **`16 B/row`** (`2 KB` at `R=128`) instead of `258 KB/row` (`33 MiB`) of full vocabulary logits, followed by an exact 2-rank reduction (`tf_ds_argmax_reduce2_kernel`) preserving bit-identical tie/NaN semantics.
- **Calibrated 128-Row GB300 Cost Models & DSpark Draft Pipeline (`zig/src/families/dsv41/{draft,weights,model}.zig`):**
  - Built-in 128-entry `gb300_fp8_round_ms` (`6.50 → 51.00 ms`, `gb300_fp8_draft_ms = 0.55 ms/step`) for `2× GB300 TP=2` and 64-entry `tp1_round_ms` (`9.4 → 62.4 ms`, `tp1_draft_ms = 0.65 ms/step`) for `1× GB300 TP=1` — wired automatically with zero `TF_DS_ROUND_MS` / `TF_DS_DRAFT_MS` env overrides.
  - Zero-copy contiguous `absorbMany`, direct `mxfp4_experts.decode` draft MoE with `dr.par` shared-expert overlap, side-stream Sinkhorn under `TF_DS_HC_SIDE`, and pinned async draft readback staging.
- **Single-Station `1× GB300 TP=1` Turbo + Out-of-Sample Calibrated Cold-Expert Profile (`zig/src/families/dsv41/{weights,expert_profile_v41_flash.txt,mxfp4_experts,native}.zig`):**
  - Runs the full `285.5 GiB` target + DSpark checkpoint + `188.8 GiB` host Engram on **one** `249.8 GiB` GB300 + Grace LPDDR5X workstation (`TF_TP_WORLD=1`, zero RDMA, zero NCCL via `Comm.local()`).
  - Embedded 80-prompt out-of-sample activation profile (`HostExpertPolicy.profile`, default for `TP=1`, overridable via `TF_DS_HOST_EXPERT_POLICY=bias_hi` or `TF_DS_HOST_EXPERT_PROFILE=<path>`) cuts held-out Grace NVLink-C2C expert fetches from `13.7%` (`bias_hi`) → **`3.0%` at C1 / `3.4%` at C4** (`4.5×` reduction), combined with 512B-coalesced NVLink-C2C SMEM staging (`384.8 GB/s`, 97% of hardware ceiling) and host-first CTA overlap.
- **Engram Host Pipeline & Pinned Async Logits (`zig/src/families/dsv41/{engram_io,prompt,round,model}.zig`):**
  - CUDA pinned host staging (`cuMemHostAlloc`) + dual per-layer device buffers (`rd.e_in[2]`), 8-core parallel CPU Engram row decoding (`Pool.decodeMmap` / `Pool.decodeBuf`), opt-in `TF_DS_ENGRAM_MMAP=1` unified 40-layer CUDA graph, and pinned async `Model.logits` D2H.

## Hardware & Memory Footprint

- **2× GB300 (`TP=2`):** 2× NVIDIA DGX Station GB300 (`sm_103a`, 250 GiB HBM3e/GPU), dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`. `157.0 GiB` total HBM/GPU (including `7.52 GiB` BF16 dense/shared/router cache, `83.3 GiB` free HBM3e/GPU at `131,072` ctx, 16 streams).
- **1× GB300 (`TP=1`):** 1× NVIDIA DGX Station GB300 (`249.8 GiB` HBM3e + `494 GiB` Grace LPDDR5X over NVLink-C2C). `240.8 GiB` HBM3e (`70/384` Grace cold experts/layer + host `embed.weight`, `65,536` ctx, 16 streams, DSpark ON) / `240.0 GiB` HBM3e (`60/384` Grace, `--no-drafts`).

## Standardized Benchmark Results — `2× GB300 TP=2` (`max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`, `TF_DS_ENGRAM_MMAP=1`, zero cost-model overrides, warm)

| Benchmark | EXL3 2.7bpw (`2× GB300`) | V9.1 `BF16` | V10 `BF16` (`RR=96/128`) | **V12 `BF16 RDMA` (`RR=96`, `D1`)** | **V12 `BF16 RDMA` (`RR=128`, `D1`)** | **V12 `BF16` (`--no-drafts`, `D0`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `387.5` | `419.6` | **`421.5`** (`+49.5%` vs EXL3) | **`421.5`** | `145.2` |
| **C1 code (`tok/s`)** | `238.6` | `336.0` | `363.6` | `364.9` | **`365.1`** (`+53.0%` vs EXL3) | **`147.1`** |
| **C1 chat (`tok/s`)** | `181.2` | `265.6` | `281.5` | `281.1` | **`282.1`** (`+55.7%` vs EXL3) | `146.7` |
| **Prefill 1.7k (`1664 + 32`)** | — | `0.352s` | `0.350s` | **`0.3389s`** | **`0.3389s`** | — |
| **C2 aggregate (`tok/s`)** | — | `380.4` | `439.3` | **`478.6`** (`241.5` med) | `478.5` (`241.4` med) | — |
| **C4 aggregate (`tok/s`)** | — | `559.6` | `663.8` | `720.0` (`184.8` med) | **`720.9`** (`185.0` med) | `492.3` |
| **C8 aggregate (`tok/s`)** | — | `846.9` | `961.1` | **`1,083.1`** (`143.3` med) | `1,072.8` (`140.8` med) | — |
| **C16 aggregate (`tok/s`)** | `551.3` | `1,142.3` | `1,288.8` | `1,444.0` (`94.0` med) | **`1,480.4`** (`97.4` med, **`+168.5%` vs EXL3**) | **`1,262.0`** (`+31.9%` vs V9.1) |

## Single-Station `1× GB300 TP=1` Results (Unified V12 Binary, Zero RDMA, Zero NCCL, `max_tokens=256`, `RR=64`, `ctx=65536`, zero cost-model overrides)

| Config (`1× GB300 TP=1`) | Grace Split Policy | GPU HBM3e | C1 math | C1 code | C1 chat | C2 agg | C4 agg | C8 agg | C16 agg | Prefill 1.7k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial `TP=1` (`H=8` whole-layer, 128 tok) | 8 whole layers (`53.8 GiB`) | `243.7 GiB` | `123.4` | `98.9` | `99.7` | `144.8` | `206.0` | `255.7` | `281.6` | — |
| V9.1 `D1` (`DSpark ON`) | `70/384` `bias_hi` (`50.3 GiB`) | `240.8 GiB` | `222.4` | `209.0` | `174.0` | `223.4` | `246.9` | `386.8` | `471.4` | `0.531s` |
| V11 `D1` (`MXFP8=1 + HotSwap`) | `70/384` `profile` + hot swap | `240.8 GiB` | `266.8` | `223.1` | `202.5` | `325.7` | `462.0` | `603.7` | `755.4` | `0.454s` |
| **V12 `D1` (`FP8 Exact + HotSwap`)** | **`70/384` `profile` + hot swap** | **`240.8 GiB`** | **`306.7`** (`+37.9%` vs V9.1!) | **`284.6`** (`+36.2%`) | **`227.2`** (`+30.6%`) | `326.5` | `458.9` | `604.9` | `714.9` (`+51.7%`) | `0.448s` |
| **V12 `D0` (`FP8 Exact + HotSwap`, `--no-drafts`)** | **`60/384` `profile` + hot swap** | **`240.0 GiB`** | `110.3` | `108.8` | `109.9` | `209.4` | `373.3` | `595.1` | **`763.2`** (`+30.9%`) | — |
| **V12 `D1` (`MXFP8=1 + HotSwap`, 0 VRAM)** | **`70/384` `profile` + hot swap** | **`240.8 GiB`** | `291.0` | `238.1` | `213.2` | **`347.7`** (`178.6` med) | **`506.6`** (`+105.2%` vs V9.1!) | **`679.5`** (`85.9` med) | **`853.3`** (`54.7` med, **`+81.0%` vs V9.1, `+54.8%` vs `2×` EXL3!**) | **`0.435s`** |
| **V12 `D0` (`MXFP8=1 + HotSwap`, `--no-drafts`)** | **`60/384` `profile` + hot swap** | **`240.0 GiB`** | **`110.8`** | **`110.0`** | **`110.7`** | `210.8` | `385.9` | `628.4` | `838.7` | — |

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

### `2× GB300 TP=2` — V10 `BF16 RDMA` (`TF_RDMA_BF16=1`, `RR=96` & `RR=128`, `D0 == D1 == repeat == V9.1`)

| Prompt | `DSpark ON` (`RR=96` & `RR=128`) SHA-256 | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `bdcc5a9e9cbe6ffd` (`363.6 tok/s`) | `bdcc5a9e9cbe6ffd` (`146.1 tok/s`) | — | **EXACT MATCH (= V9.1)** |
| `chat` (256 tok) | `9f643bc6e9600d88` (`281.5 tok/s`) | `9f643bc6e9600d88` (`146.4 tok/s`) | `9f643bc6e9600d88` (`100%`) | **EXACT MATCH (= V9.1)** |
| `math` (256 tok) | `3c85548536c50bc5` (`419.6 tok/s`) | `3c85548536c50bc5` (`146.7 tok/s`) | — | **EXACT MATCH (= V9.1)** |

### `2× GB300 TP=2` — V10 `F32 RDMA` (`TF_RDMA_BF16=0`, `RR=128` / `96`, `D0 == D1 == repeat == V9.1`)

| Prompt | `DSpark ON` SHA-256 (16 hex) | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `25351c67f0b0bf0e` (`308.3 tok/s`) | `25351c67f0b0bf0e` (`145.2 tok/s`) | — | **EXACT MATCH (= V9.1)** |
| `chat` (256 tok) | `13e3ec8c6e9a5b2b` (`272.8 tok/s`) | `13e3ec8c6e9a5b2b` (`145.6 tok/s`) | `13e3ec8c6e9a5b2b` (`100%`) | **EXACT MATCH (= V9.1)** |
| `math` (256 tok) | `28bc898a84540244` (`396.7 tok/s`) | `28bc898a84540244` (`145.7 tok/s`) | — | **EXACT MATCH (= V9.1)** |

### `1× GB300 TP=1` — Unified V10 Binary (`D0 == D1 == repeat`, `max_tokens=256`)

| Mode / Prompt | `DSpark ON` (`70/384` Grace) SHA-256 | `DSpark OFF` (`60/384` Grace) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `FP8 Exact` — `code` | `12d5ee3c53d7f03e` (`274.0 tok/s`) | `12d5ee3c53d7f03e` (`100.5 tok/s`) | — | **EXACT MATCH (= V9.1)** |
| `FP8 Exact` — `chat` | `6bec6908ad7b2532` (`215.2 tok/s`) | `6bec6908ad7b2532` (`108.4 tok/s`) | `6bec6908ad7b2532` (`100%`) | **EXACT MATCH (= V9.1)** |
| `FP8 Exact` — `math` | `19e5c188f8bfadba` (`295.4 tok/s`) | `19e5c188f8bfadba` (`109.8 tok/s`) | — | **EXACT MATCH (= V9.1)** |
| `MXFP8 TC + HotSwap` (V11) — `code` | `df708ba96d46705c` (`223.1 tok/s`) | `df708ba96d46705c` (`109.7 tok/s`) | — | **EXACT MATCH** |
| `MXFP8 TC + HotSwap` (V11) — `chat` | `04d91d8aa8b2a996` (`202.5 tok/s`) | `04d91d8aa8b2a996` (`110.4 tok/s`) | `04d91d8aa8b2a996` (`100%`) | **EXACT MATCH** |
| `MXFP8 TC + HotSwap` (V11) — `math` | `50decb5259a75b44` (`266.8 tok/s`) | `50decb5259a75b44` (`110.5 tok/s`) | — | **EXACT MATCH** |
