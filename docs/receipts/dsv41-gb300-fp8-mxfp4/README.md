# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (NVIDIA GB300 — `TP=2` & Single-Station `TP=1`)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **NVIDIA DGX Station GB300** — supporting both **2× GB300 (`TP=2`, dual-rail RoCE v2 RDMA)** and **1× GB300 single-station (`TP=1`, zero RDMA, zero NCCL, Grace NVLink-C2C pinned zero-copy per-expert cold split)**.

## Architecture & Kernel Summary (V13)

- **Bit-Exact Low-R (`R <= 8`) & High-R Token-Split Swap-AB MXFP4 Grouped MoE (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/{mxfp4_experts,weights}.zig`):**
  - V13 low-R kernels (`gu_lo4`/`gu_lo3`/`dn_lo` + `*_split`: gate and up in separate warps of a 32-column CTA, 16-row scale block in one `cp.async` pass, lane-own X ring, down-weight prefetch before `griddepcontrol.wait`; opt-out `TF_DS_MXFP4_V13=0`) cut `R <= 8` routed MoE by **`-15%` to `-19%`** (`TP=2` `R=6`: `92.7 → 75.2 µs`; `TP=1` `R=2`: `96.6 → 78.2 µs`) with **0 bit differences** vs V10/V12 and exact row invariance across `R=1..128`.
  - V12 token-tile swap-AB kernels (`gu_tk`/`dn_tk` + NVLink-C2C `*_split`, 1 CTA per `(expert, 8-token tile)` with CTA-shared async activation staging and 16B scale-block loads; `R >= 9` on HBM-only `TP=2`, `R >= 2` on Grace-split `TP=1`, opt-out `TF_DS_MXFP4_V12=0`) eliminate hot-expert serialization and scale-load stalls: **`-23.7%` at `R=16`**, **`-33.5%` at `R=64` (`-6.8 ms/round`)**, **`-36.4%` at `R=96` (`-9.7 ms/round`)**, and **`-38.6%` at `R=128` (`-12.6 ms/round`)** on `TP=2` (`4.63 TB/s` peak on `TP=1`), with **0 bit differences** vs V10/V11.
  - **Dynamic Grace ↔ HBM3e Hot-Expert Swap (`TF_DS_HOT_SWAP=1`, `1× GB300 TP=1`):** piggybacks per-layer usage tracking on `group_decode_split` and in-place NVLink-C2C weight swaps on the combine launch (0 extra kernel launches, 100% CUDA-graph-safe, 100% SHA-256 bit-exact), cutting Grace expert fetches **4×** (`2.66% → 0.66%`).
  - Shared expert (`sh_w1`/`sh_w3`/`swiglu_bf16`/`sh_w2`) overlapped on a dedicated parallel CUDA stream (`rd.par`, `4 MiB` `cublasLt` workspace) concurrently with routed MXFP4 experts (plus opt-in `TF_DS_MXFP8_SH=1` MXFP8 shared expert), followed by deterministic slot-order combine.
- **Native `sm_103a` Sparse Attention + Fused Inverse RoPE, Query MXFP8 & Router BF16 Cache (`zig/kernels/cuda/dsv41_fp8.cu`, `zig/src/families/dsv41/{fp8_linear,prompt,round,model}.zig`):**
  - Native Blackwell `sm_103a` sparse MLA decode (`tf_dsv41_sparse_attn_decode_rope` + bit-exact `tf_dsv41_sparse_attn_merge_rope`, `TF_DS_NATIVE_ATTN=0` opt-out) handles full `H=32` and `H=64` in one launch with fused inverse RoPE (`1.5×–3.2×` faster across `ctx=64..512`, `0` row-0 diffs across `R=1..96`, `0/4,800` replay diffs; gated purely on `rd.kk <= 128` so `D0 == D1` parity never depends on `R`).
  - **Full Query MXFP8 (`prompt.groupedRotated`, `TF_DS_MXFP8_Q=0` opt-out):** shares one activation pack across both `wq_b` halves and `idx_wq_b`, cutting `1× GB300` query projection **`3.4×–10.3×`** (`184.4 → 17.9 µs` at `R=96`), paired with `fp8_linear.buildRouterBf16` (`150 MiB` router BF16 cache when `dense_mxfp8=1`) and fused `N=1920` BF16 `a_in` (`18.5 → 10.9 µs`, `TF_DS_AIN_FUSE=0`).
- **Auto Engram RAM-mmap, Zero-Copy `TP=1` Gathers, Side-Stream `WORLD=1` Mix & Fused Ratio-2 Compress (`zig/src/families/dsv41/{engram_io,round,draft,tri_hc,ops,model,weights}.zig`, `zig/kernels/cuda/dsv41_ops.cu`):**
  - `engram_io.shouldMmap` auto-enables RAM-mmap on Linux hosts with `MemTotal >= 384 GiB` and `MemAvailable >= 220 GiB` (`TF_DS_ENGRAM_MMAP=0` opt-out), eliminating `1.5–3.0 ms/round` blocking O_DIRECT reads and unifying all 40 layers + head into a single CUDA graph.
  - `world == 1` zero-copy gather aliasing (`ga = pa`, `gm = pm`, `ekg = ek`, eliminating 86 D2D copies/round), `tri_hc.hcPre2SideW1` offloading `WORLD=1` `_hc_mix_part` + `_hc_sinkhorn` onto the side stream (`TF_DS_HC_W1_FUSE=0` opt-out), and fused ratio-2 `compress2` (`6 launches + memset → 2`, `TF_DS_COMP2_FUSE=0` opt-out).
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

## Standardized Benchmark Results — `2× GB300 TP=2` (`max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`, zero cost-model / Engram overrides, warm)

| Benchmark | EXL3 2.7bpw (`2× GB300`) | V9.1 `BF16` | V12 `BF16 RDMA` (`RR=128`, `D1`) | **V13 `BF16 RDMA` (`RR=128`, `D1`)** | **V13 `NATIVE_ATTN=0` (V10 hashes, `D1`)** | **V13 `BF16` (`--no-drafts`, `D0`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `387.5` | `421.5` | **`469.2`** (`+66.4%` vs EXL3!) | `458.2` | **`171.8`** (`+17.1%` vs V12!) |
| **C1 code (`tok/s`)** | `238.6` | `336.0` | `365.1` | `389.4` (`+63.2%` vs EXL3) | **`393.9`** (`+65.1%`) | `171.2` |
| **C1 chat (`tok/s`)** | `181.2` | `265.6` | `282.1` | `307.0` (`+69.4%` vs EXL3) | **`313.4`** (`+73.0%`) | `170.0` |
| **C2 aggregate (`tok/s`)** | — | `380.4` | `478.5` | `440.9` (`224.1` med) | **`492.3`** (`250.3` med) | `314.8` |
| **C4 aggregate (`tok/s`)** | — | `559.6` | `720.9` | `676.6` (`171.9` med) | `713.2` (`182.7` med) | **`546.6`** (`+11.0%` vs V12!) |
| **C8 aggregate (`tok/s`)** | — | `846.9` | `1,083.1` | **`1,138.4`** (`144.9` med!) | `1,087.6` (`143.1` med) | **`885.9`** |
| **C16 aggregate (`tok/s`)** | `551.3` | `1,142.3` | `1,480.4` | **`1,502.7`** (`97.6` med, **`+172.6%` vs EXL3!**) | `1,500.5` (`98.1` med) | **`1,265.4`** |

## Single-Station `1× GB300 TP=1` Results (Unified V13 Binary, Zero RDMA, Zero NCCL, `max_tokens=256`, `RR=64`, `ctx=65536`, zero cost-model / Engram overrides, warm)

| Config (`1× GB300 TP=1`) | Grace Split Policy | GPU HBM3e | C1 math | C1 code | C1 chat | C2 agg | C4 agg | C8 agg | C16 agg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial `TP=1` (`H=8` whole-layer, 128 tok) | 8 whole layers (`53.8 GiB`) | `243.7 GiB` | `123.4` | `98.9` | `99.7` | `144.8` | `206.0` | `255.7` | `281.6` |
| V9.1 `D1` (`DSpark ON`) | `70/384` `bias_hi` (`50.3 GiB`) | `240.8 GiB` | `222.4` | `209.0` | `174.0` | `223.4` | `246.9` | `386.8` | `471.4` |
| V12 `D1` (`FP8 Exact + HotSwap`) | `70/384` `profile` + hot swap | `240.8 GiB` | `306.7` | `284.6` | `227.2` | `326.5` | `458.9` | `604.9` | `714.9` |
| V12 `D1` (`MXFP8=1 + HotSwap`) | `70/384` `profile` + hot swap | `240.8 GiB` | `291.0` | `238.1` | `213.2` | `347.7` | `506.6` | `679.5` | `853.3` |
| **V13 `D1` (`FP8 Exact + HotSwap`)** | **`70/384` `profile` + hot swap** | **`240.8 GiB`** | **`334.1`** (`+50.2%` vs V9.1) | `271.8` | **`233.3`** | **`338.6`** | **`466.4`** | `594.3` | **`727.7`** |
| **V13 `D0` (`FP8 Exact + HotSwap`, `--no-drafts`)** | **`60/384` `profile` + hot swap** | **`240.0 GiB`** | `141.4` | `139.7` | `141.2` | `249.8` | `410.3` | `634.4` | **`805.3`** (`+5.5%` vs V12) |
| **V13 `D1` (`MXFP8=1 + HotSwap`, 0 VRAM)** | **`70/384` `profile` + hot swap** | **`240.8 GiB`** | **`354.9`** (**`+22.0%` vs V12, `+25.9%` vs `2×` EXL3!**) | **`310.6`** (`+30.5%` vs V12!) | **`249.4`** (`+17.0%` vs V12!) | `339.4` | `499.3` | **`754.5`** (`96.5` med, `+11.0%` vs V12!) | **`963.6`** (`63.7` med, **`+104.4%` vs V9.1, `+74.8%` vs `2×` EXL3!**) |
| **V13 `D0` (`MXFP8=1 + HotSwap`, `--no-drafts`)** | **`60/384` `profile` + hot swap** | **`240.0 GiB`** | **`141.7`** (`+28.2%` vs V12!) | **`140.4`** | **`142.1`** | **`248.9`** | **`427.9`** | **`667.2`** | **`932.0`** (`+11.1%` vs V12!) |

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

### `2× GB300 TP=2` — V13 `BF16 RDMA` (`RR=128`, `D0 == D1 == repeat`)

| Prompt | `DSpark ON` (`RR=128`) SHA-256 | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `5c421b852fe9c9ee` (`389.4 tok/s`) | `5c421b852fe9c9ee` (`171.2 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `6ea9a560f59157b3` (`307.0 tok/s`) | `6ea9a560f59157b3` (`170.0 tok/s`) | `6ea9a560f59157b3` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `3f990ad55e79b818` (`469.2 tok/s`) | `3f990ad55e79b818` (`171.8 tok/s`) | — | **EXACT MATCH** |
| *(opt-out `TF_DS_NATIVE_ATTN=0`)* | `bdcc5a9e9cbe6ffd` / `9f643bc6e9600d88` / `3c85548536c50bc5` | — | `9f643bc6e9600d88` (`100%`) | **EXACT MATCH (= V9.1/V10/V12)** |

### `1× GB300 TP=1` — Unified V13 Binary (`D0 == D1 == repeat`, `max_tokens=256`)

| Mode / Prompt | `DSpark ON` (`70/384` Grace) SHA-256 | `DSpark OFF` (`60/384` Grace) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `MXFP8 TC + HotSwap` — `code` | `05d14dd5bcf13324` (`310.6 tok/s`) | `05d14dd5bcf13324` (`140.4 tok/s`) | — | **EXACT MATCH** |
| `MXFP8 TC + HotSwap` — `chat` | `ceff9d066a76ad93` (`249.4 tok/s`) | `ceff9d066a76ad93` (`142.1 tok/s`) | `ceff9d066a76ad93` (`100%`) | **EXACT MATCH** |
| `MXFP8 TC + HotSwap` — `math` | `ca5228e22971cec3` (`354.9 tok/s`) | `ca5228e22971cec3` (`141.7 tok/s`) | — | **EXACT MATCH** |
| `FP8 Exact + HotSwap` — `code` | `1fe8552a3e780a17` (`271.8 tok/s`) | `1fe8552a3e780a17` (`139.7 tok/s`) | — | **EXACT MATCH** |
| `FP8 Exact + HotSwap` — `chat` | `ac62b2fbff8cdc1f` (`233.3 tok/s`) | `ac62b2fbff8cdc1f` (`141.2 tok/s`) | `ac62b2fbff8cdc1f` (`100%`) | **EXACT MATCH** |
| `FP8 Exact + HotSwap` — `math` | `c69d2f452d862ab7` (`334.1 tok/s`) | `c69d2f452d862ab7` (`141.4 tok/s`) | — | **EXACT MATCH** |
