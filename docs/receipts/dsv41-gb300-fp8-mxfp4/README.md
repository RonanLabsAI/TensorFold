# DeepSeek-V4.1-Flash-1017 Official FP8+MXFP4 Native `sm_103a` Receipt (NVIDIA GB300 — `TP=2` & Single-Station `TP=1`)

Pure native ARM64 Zig + `sm_103a` CUDA support for the official unquantized release checkpoint **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (`F8_E4M3` `32×32` `UE8M0` dense linears + `MXFP4` `E2M1` + `UE8M0` 384 routed experts + `BF16` embed/head/compressor/indexer.wk, zero sidecar) on **NVIDIA DGX Station GB300** — supporting both **2× GB300 (`TP=2`, dual-rail RoCE v2 RDMA)** and **1× GB300 single-station (`TP=1`, zero RDMA, zero NCCL, Grace NVLink-C2C pinned zero-copy per-expert cold split)**.

## Architecture & Kernel Summary (V17)

- **Bit-Exact `sm_103a` Scaled-E2M1 & Grace-Interleaved Swap-AB MXFP4 Grouped MoE (`zig/kernels/cuda/dsv41_mxfp4_experts.cu`, `zig/src/families/dsv41/{mxfp4_experts,weights}.zig`):**
  - **V16 Hardware Scaled FP4 Decode + Multi-Tile Down (`TF_DS_MXFP4_V16=0` opt-out):** Uses Blackwell `sm_103a`'s single-instruction `cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0` (cutting weight decode from `280 → 156` instructions/chunk) paired with 2–5 column-tile multi-tile down CTAs (`R=128` down: `194.9 → 160.2 µs`). Breaks past **`5.3 TB/s`** effective weight bandwidth on TP=2 HBM (`-13.5%` at `R=37`, `-16.9%` at `R=128`, faster at every `R=1..128` across all three configs) with **`0` bit differences** across all 45 `(config, R)` points and `0` compute-sanitizer (`memcheck`/`racecheck`/`synccheck`) errors.
  - **V15 Grace/HBM CTA Interleave (`TF_DS_MXFP4_V15=0` opt-out):** Evenly interleaves Grace NVLink-C2C tiles among HBM tiles at `R=9..128` (and caps high-R Grace-split gate/up at 96 registers), cutting Grace-split MoE microbenches **`13–18%`** at `R=16..128` and **`6–11%`** at `R=2..8` with `0` bit differences.
  - Built atop V13 low-R (`R <= 8`, `-15%` to `-19%`) and V12 token-tile (`R=16..128`) Swap-AB kernels, **Dynamic Grace ↔ HBM3e Auto-HotSwap** (`TF_DS_HOT_SWAP`, default ON for `TP=1`, 0 extra kernel launches, 4× fewer Grace fetches), and `rd.par` overlapped shared expert.
- **Native `sm_103a` Sparse Attention (Target + DSpark BF16-Comp), Native Prompt/Decode Indexer Scoring & Fast Router (`zig/kernels/cuda/dsv41_fp8.cu`, `zig/src/families/dsv41/{fp8_linear,prompt,round,draft}.zig`):**
  - **All-`-1` Masked-Block Skip + DSpark BF16-Comp Sparse Attention (`TF_DS_NATIVE_ATTN=0` opt-out):** Skips all-`-1` compressed tiles via warp ballot (beating Triton in **120/120** GB300 cases; `HD=512, H=32, R=6` 64-valid picks dropped `17.79 → 11.97 µs` vs Triton `31.87 µs`; dense latency down `2.9–15.0%`), and extends `sparseAttnDecodeRopeBf16` to DSpark's 3 BF16 compressed-key stages (**`8.79 µs` vs Triton `14.84 µs`**, `1.69×` faster, stride-aware `pick_pad` at `R > 16`).
  - **Native `sm_103a` Prompt & Decode Indexer Scoring (`TF_DS_NATIVE_IDX=0`, `TF_DS_NATIVE_DEC_IDX=0` opt-outs):** Replaces Triton `_index_score_rows` / `_index_score`, permanently eliminating `MissingTritonVariant` on arbitrary non-multiple-of-16 prompt lengths (verified at `1,779`, `4,243`, and `8,443` tokens — `12,170 tok/s` effective prefill at 8k) while running **`1.20–2.37×` faster** than Triton on aligned prompt shapes and **`1.62–1.78×` faster** on decode FP4 keys (bit-exact vs Triton).
  - **Live-checkpoint `a_in` fusion (`TF_DS_AIN_FUSE=0`), fast native `m_rt` router (`TF_DS_NATIVE_ROUTE=0`, `1.80 → 1.50 µs` at `R=36`), and Full Query MXFP8 (`TF_DS_MXFP8_Q=0`, `3.4×–10.3×` on `1× GB300`).**
- **Launch Fusions, Zero-Stall Engram Pipeline & Early Engram Overlap (`zig/kernels/cuda/dsv41_ops.cu`, `zig/src/families/dsv41/{ops,draft,round,engram,engram_io,rank_cache,tri_hc}.zig`):**
  - **V15/V16 Launch Fusions:** Fused DSpark confidence head (`tf_dsv41_dspark_conf`, **`36 → 1` kernel/GEMM launches** at `N=16`, `TF_DS_CONF_FUSE=0`), fused 4-wide vectorized `q_norm + kvNormRope` (`tf_dsv41_q_kv_norm_rope`, **`-40` launches/round**, `TF_DS_QKV_FUSE=0`), fused 3-stage DSpark `absorbKeys` (`tf_dsv41_kv_norm_rope_multi`, `3 → 1`, `TF_DS_ABSORB_FUSE=0`), and early Engram projection+gather+sum overlap ahead of `joinSide` (`TF_DS_ENGRAM_FUSE=0`).
  - Auto Engram RAM-mmap (`MemTotal >= 384 GiB && MemAvailable >= 220 GiB`) + `MADV_RANDOM` + `POSIX_FADV_DONTNEED` after rank-cache load + single-wake `Pool.decodeMmapPair` + comptime 256×256 LUT `decodeRow`, plus `world == 1` zero-copy gather aliasing (`-86` D2D copies/round) and fused ratio-2 `compress2`.
- **GB300-Tuned 8-Slot Adaptive 2/4-Chunk BF16 RDMA Ring (`zig/kernels/cuda/dsv41/rdma_gather.cu`, `zig/src/families/dsv41/{rdma,rdma_seq}.zig`):**
  - 8-slot ring, `IBV_SEND_INLINE` (`<= 208 B`), alternating single-rail writes (`<= 256 KiB`), fused half-bandwidth BF16 stage/collect (`TF_RDMA_BF16=1`), and **adaptive pipelined chunking** (`2` chunks at `320–640 KiB`, `4` chunks at `>= 640 KiB`, override `TF_RDMA_CHUNKS=2|3|4`): live 2-node RoCE hits **`9.65 µs`** (`R=1`), **`24.30 µs`** (`R=32`, `-1.01 µs`), **`36.70 µs`** (`R=64`, `-2.55 µs`), **`49.71 µs`** (`R=96`, `-1.70 µs`), **`63.03 µs`** (`R=128`, `-1.65 µs`, **`20.8 GB/s`** = 83% dual-100G line rate, `0` errors).
  - Paired with **TP=2 Greedy Head-Gather Argmax Shortcut** (`16 B/row` vs `258 KB/row`), deterministic `cublasLt` BF16 / zero-VRAM `cublasLt` MXFP8 Tensor Core paths, and calibrated `gb300_fp8_round_ms` / `tp1_round_ms` cost tables.

## Hardware & Memory Footprint

- **2× GB300 (`TP=2`):** 2× NVIDIA DGX Station GB300 (`sm_103a`, 250 GiB HBM3e/GPU), dual-rail RoCE v2 RDMA (`TF_RDMA_DEVICES`), `CUDA 13.2`, `Zig 0.17.0`. `157.0 GiB` total HBM/GPU (`7.52 GiB` BF16 dense/shared/router cache, `83.3 GiB` free HBM3e/GPU at `131,072` ctx, 16 streams).
- **1× GB300 (`TP=1`):** 1× NVIDIA DGX Station GB300 (`249.8 GiB` HBM3e + `494 GiB` Grace LPDDR5X over NVLink-C2C). `240.8 GiB` HBM3e (`70/384` Grace cold experts/layer + host `embed.weight`, `65,536` ctx, 16 streams, DSpark ON) / `240.0 GiB` HBM3e (`60/384` Grace, `--no-drafts`).

## Standardized Benchmark Results — `2× GB300 TP=2` (`max_tokens=256`, `temperature=0`, `TF_DS_L2_PREFETCH=0`, zero cost-model / Engram overrides, warm)

| Benchmark | EXL3 2.7bpw (`2× GB300`) | V9.1 `BF16` | V14 `BF16 RDMA` (`RR=128`, `D1`) | **V17 `BF16 RDMA` (`RR=128`, `D1`)** | **V17 `BF16` (`--no-drafts`, `D0`)** |
|---|---:|---:|---:|---:|---:|
| **C1 math (`tok/s`)** | `281.9` | `387.5` | `476.6` | **`481.1`** (**`+70.7%` vs EXL3!**) | **`180.4`** (`5.54 ms/tok`, `+4.6%` vs V14!) |
| **C1 code (`tok/s`)** | `238.6` | `336.0` | `394.1` | **`445.4`** (**`+86.7%` vs EXL3!**) | **`179.8`** (`+5.7%` vs V14!) |
| **C1 chat (`tok/s`)** | `181.2` | `265.6` | `322.9` | **`325.1`** (**`+79.4%` vs EXL3!**) | **`180.2`** (`+7.1%` vs V14!) |
| **C2 aggregate (`tok/s`)** | — | `380.4` | `453.9` | **`474.7`** (`243.3` med) | **`318.5`** (`+6.3%` vs V14!) |
| **C4 aggregate (`tok/s`)** | — | `559.6` | `716.5` | **`772.3`** (`195.9` med, **`+7.8%` vs V14!**) | **`567.9`** (`+3.4%` vs V14!) |
| **C8 aggregate (`tok/s`)** | — | `846.9` | `1,157.9` | **`1,169.3`** (`155.7` med; **`1,203.7`** at `QKV=0`) | **`916.3`** (`+5.4%` vs V14!) |
| **C16 aggregate (`tok/s`)** | `551.3` | `1,142.3` | `1,567.4` | **`1,574.5`** (**`104.9` med/stream! `1,602.3` at `QKV=0`, `+185.6%` vs EXL3!**) | **`1,417.0`** (**`+12.5%` / `+157.1 tok/s` vs V14!**) |

- **Long-Prompt Non-Mod-16 Prefill Verification (`2× GB300`, `temperature=0`, `max_tokens=48`):** `1,779` tokens (`mod16=3`) in `0.549s`, `4,243` tokens (`mod16=3`) in `0.702s` (`6,048 tok/s` effective), `8,443` tokens (`mod16=11`) in `0.694s` (**`12,170 tok/s` effective**) — zero `MissingTritonVariant` errors.

## Single-Station `1× GB300 TP=1` Results (Unified V17 Binary, Zero RDMA, Zero NCCL, Auto-HotSwap, `max_tokens=256`, `RR=64`, `ctx=65536`, zero overrides, warm)

| Config (`1× GB300 TP=1`) | Grace Split Policy | GPU HBM3e | C1 math | C1 code | C1 chat | C2 agg | C4 agg | C8 agg | C16 agg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial `TP=1` (`H=8` whole-layer, 128 tok) | 8 whole layers (`53.8 GiB`) | `243.7 GiB` | `123.4` | `98.9` | `99.7` | `144.8` | `206.0` | `255.7` | `281.6` |
| V9.1 `D1` (`DSpark ON`) | `70/384` `bias_hi` (`50.3 GiB`) | `240.8 GiB` | `222.4` | `209.0` | `174.0` | `223.4` | `246.9` | `386.8` | `471.4` |
| V14 `D1` (`MXFP8=1`, `kk=512`, auto-HotSwap) | `70/384` `profile` + auto hot swap | `240.8 GiB` | `358.7` | `302.3` | `277.9` | `361.5` | `516.3` | `770.1` | `954.3` |
| **V17 `D1` (`MXFP8=1`, `kk=512`, auto-HotSwap)** | **`70/384` `profile` + auto hot swap** | **`240.8 GiB`** | **`388.3`** (**`+74.6%` vs V9.1, `+37.7%` vs `2×` EXL3!**) | **`336.5`** (**`+41.0%` vs `2×` EXL3!**) | **`276.6`** (**`+52.6%` vs `2×` EXL3!**) | **`407.2`** (`208.1` med!) | **`595.4`** (`149.3` med, **`+15.3%` vs V14!**) | **`910.3`** (**`114.5` med, `+18.2%` vs V14!**) | **`1,113.7`** (**`71.9` med, `+136.3%` vs V9.1, `2.02×` faster than `2×` EXL3 on ONE GPU!**) |
| **V17 `D0` (`MXFP8=1`, `--no-drafts`, `kk=512`)** | **`60/384` `profile` + auto hot swap** | **`240.0 GiB`** | **`168.8`** (`5.92 ms/tok`, **`+12.3%` vs V14!**) | **`166.7`** | **`169.0`** | **`287.2`** | **`485.5`** | **`756.1`** | **`1,078.8`** (**`+24.5%` / `+212.3 tok/s` vs V14!**) |

## Bit-Exact Determinism & DSpark Parity Gate (100% PASS)

### `2× GB300 TP=2` — V17 `BF16 RDMA` (`RR=128`, `D0 == D1 == repeat`)

| Prompt | `DSpark ON` (`RR=128`) SHA-256 | `DSpark OFF` (`--no-drafts`) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `345bd93a9f85c5ba` (`445.4 tok/s`) | `345bd93a9f85c5ba` (`179.8 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `3f011b1daba03949` (`325.1 tok/s`) | `3f011b1daba03949` (`180.2 tok/s`) | `3f011b1daba03949` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `d324b4ca33b7431b` (`481.1 tok/s`) | `d324b4ca33b7431b` (`180.4 tok/s`) | — | **EXACT MATCH** |
| *(opt-out `TF_DS_QKV_FUSE=0`)* | `5c421b852fe9c9ee` / `6ea9a560f59157b3` / `3f990ad55e79b818` | identical | `6ea9a560f59157b3` (`100%`) | **EXACT MATCH (= V14)** |

### `1× GB300 TP=1` — Unified V17 Binary (`MXFP8 TC`, `kk=512`, `D0 == D1 == repeat`, `max_tokens=256`)

| Prompt | `DSpark ON` (`70/384` Grace) SHA-256 | `DSpark OFF` (`60/384` Grace) SHA-256 | Repeat Determinism | Result |
|---|---|---|---|---|
| `code` (256 tok) | `2c4b342e46b0a2da` (`336.5 tok/s`) | `2c4b342e46b0a2da` (`166.7 tok/s`) | — | **EXACT MATCH** |
| `chat` (256 tok) | `9b41d8604aea2cf7` (`276.6 tok/s`) | `9b41d8604aea2cf7` (`169.0 tok/s`) | `9b41d8604aea2cf7` (`100%`) | **EXACT MATCH** |
| `math` (256 tok) | `9dc103b0260bdd46` (`388.3 tok/s`) | `9dc103b0260bdd46` (`168.8 tok/s`) | — | **EXACT MATCH** |
