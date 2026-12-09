# TensorFold for NVIDIA GB300 (`sm_103a`) — Fleet v3.6 Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0) by **RonanLabs** on dual DGX Station GB300 workstations (`2× NVIDIA GB300 sm_103a` + `2× NVIDIA RTX PRO 6000 Blackwell sm_120`, `692.6 GiB` total VRAM, dual-rail 800 Gb/s RoCE v2 RDMA).
>
> **Full Engineering Write-Up (X Article):** [From Consumer GPU to Data-Center Silicon: Bringing TensorFold to the NVIDIA GB300](https://x.com/SJRonanMD/status/2130477878773252441)
>
> **Fleet v3.6 (`ronanlabs/gb300-fleet-v3`):** Single unified ARM64 `tensorfold-native` binary (`-Dsm=103,120 -Dnative-fp-decode=true -Dnvcc=... -Dtp-nvcc=... -Doptimize=ReleaseFast`) combining Fleet v2's `sm_103a` Swap-AB kernels with **v3.5/v3.6 Blackwell `sm_103a` zero-SMEM `L2::256B` NVFP4 experts (`decode_reg_body` + sparse `runPromptPairs`, shape-gated `dims>=2048 && width>=1024`), zero-spill `CW=4` FP8 prefill + down-only `PF=4` FP8 decode, Qwen4 native MTP + 16-stream batched QSA + weight-aware `1024`-row FP8 prefill, GLM batched glue/KDA/argmax + `plain_streams=12`, and DeepSeek-V4.1 V17 zero-override `sm_103` MXFP8 + `plain_streams=12`**. **Zero GB300 tuning overrides required**; verified across **17 frontier models**.

---

## Verified Model Matrix (17 Models Live on GB300 — Updated through Fleet v3.6)

| Model | Params / Format | Placement | Peak C1 (tok/s) | Peak Batch (tok/s) | Parity / Determinism | Recipe & Receipts |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **Amazon Ergo 1.1T** | 1.1T MoE (`MXFP4`, `584 GiB`) | **All 4 GPUs** (`2× GB300` + `2× RTX 6000`, `Split52` + Scaled MXFP4 + RoCE + Graphs) | **25.8** code / **23.0** chat (**+12–13%**) | **64.5** (C4, **+13.5%**) / **41.5** (C2) | 100% SHA-256 bit-exact vs baseline | [amazon-ergo-1.1t-4gpu.md](amazon-ergo-1.1t-4gpu.md) |
| **DeepSeek-V4.1-Flash-1017** *(Official FP8+MXFP4 V17, v3.5/v3.6)* | 552B MoE + 190 GB Engram (`FP8` + `MXFP4`, zero sidecar) | **`2× GB300 TP=2`** (`tf-dsv41-lanes`, `157 GiB/GPU`) & **`1× GB300 TP=1`** (`tensorfold-native`, Grace C2C, zero overrides) | **481.1** math (`2×`) / **363.8–388.3** math (`1×`) | **1,574.5** (C16 `2×`) / **1,061.8–1,113.7** (C16 `1×`, zero jitter) | **5/5 SHA-256** (`D1 == D0 == repeat`) | [deepseek-v4.1-flash-gb300.md](deepseek-v4.1-flash-gb300.md) |
| **DeepSeek-V4.1-Flash-1017** *(EXL3 2.7bpw)* | 552B MoE + 190 GB Engram (`EXL3 2.7bpw` + `DSpark`) | **`2× GB300 TP=2`** Native Zig (`11.7 s` load) & **`1× GB300`** | **281.9** math (`2×`) / **214.4** (`1×`) | **551.3** (C16) / **505.4** (C8) / **381.6** (C4) | 100% SHA-256 (`Zig == Py == plain`) | [deepseek-v4.1-flash-gb300.md](deepseek-v4.1-flash-gb300.md) |
| **Muse-Spark-Open-816B-A42B** | 816B MoE (`EXL3 1.8bpw`) | `2× GB300` (`TP=2`, RoCE v2, auto-ON GB300 plan) | **39.6** code / **39.4** warm chat (**+4–8%**) | **102.5** (C4 auto) / **107.4** (C4 stock) / **64.6** (C2) | 100% SHA-256 repeat exact | [muse-spark-816b-tp2.md](muse-spark-816b-tp2.md) |
| **Tencent Hy4-flash-FP8** *(v3.6 UPDATED)* | 267 GiB, 512E, 1M ctx (`W8A16` + `DFly2` + `sm_103a` `down_pf4` & `prompt_cw4`) | `2× GB300` (`TP=2`, RoCE v2 mailbox, resident Engram) | **213.1** math / **178.1** code / **165.5** chat (**+41%** vs SW!) | **586.7** (C8 plain, **+41.4%**) / **576.2** (C8 `DFly2`) / **395.0** (C4) | **100% SHA-256** (`v3.6 == v2 == SW == plain`) | [hy4-flash-fp8-tp2.md](hy4-flash-fp8-tp2.md) |
| **Full `GLM-5.3-NVFP4`** *(v3.6 UPDATED)* | Flagship MoE (`NVFP4` + MTP, `215 GiB/GPU`) | `2× GB300` (`TP=2`, `TF_GLM_TP_DIRECT=1`, RoCE mailbox + `decode_reg`) | **143.9** math / **108.1** chat / **105.6** code (**+14–21%** vs v2) | **240.6** (C8, **+16%**) / **201.2** (C4, **+38%**) / **157.5** (C2, **+22%**) | **5/5 SHA-256** (`MTP == D0 == repeat`) | [glm-5.3-and-flashnext.md](glm-5.3-and-flashnext.md) |
| **`GLM-5.3-Flash-NVFP4`** *(v3.6 UPDATED)* | Flash MoE (`NVFP4` + `DFlash2` / MTP) | `1× GB300` (`--tp 1 --rank 0`, zero overrides, `decode_reg` + batched glue) | **369.5** math / **227.3** code (`DFlash2`, **+29%** vs v2) · **283.2** math (MTP) | **776.8** (C16 MTP, **+84%** vs v2) / **761.5** (`DFlash2`, **+60%**) / **747.6** (Plain) | **5/5 SHA-256** (`DFlash2 == MTP == Plain`) | [glm-5.3-and-flashnext.md](glm-5.3-and-flashnext.md) |
| **MiniMax-M3.1-Flash** | MoE (`EXL3 3.06bpw` + `DSpark` + Vision) | `2× GB300` (`TP=2`, RoCE v2, auto-ON Plan + Graphs) | **96.0** math (`256` tok, **+12%**) / **99.1** code (`128` tok) | **164.7** (C4 `128` tok) / **142.0** (C4 `256` tok) | 100% SHA-256 repeat exact | [minimax-m3.1-flash-tp2.md](minimax-m3.1-flash-tp2.md) |
| **Nemotron-3.5-Super-VL-120B** | 120B-A12B VL MoE (`NVFP4`, `--vision` + MTP) | `1× GB300` (zero overrides; v3.6 shape-gated invariance) | **530.8** math / **420.7** code (**+30–34%**) | **1,280.8** (C16, **+60.3%**) / **1,044.2** (C8) | **5/5 SHA-256** (`D1 == D0 == repeat`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Nemotron-3.5-Bolt-74B** | 74B-A9B MoE (`24GB` compact + MTP) | `1× GB300` (zero overrides) | **200.9** code / **187.9** chat / **180.1** math | **1,391.5** (C16 D0, **+59.5%**) / **1,389.7** (C16 D1) | **5/5 SHA-256** (`D1 == D0 == repeat`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Nemotron-3.5-Lightning-30B** *(v3.6 UPDATED)* | 30B-A3B MoE (`NVFP4` + Affine4 MTP + `decode_reg`) | `1× GB300` (zero overrides; `TF_NVFP4_REG` **+3–7%**) | **924.8–980.2** math / **779.4–788.0** code | **2,922–3,039** (C16 D0) / **2,745–2,917** (C16 D1) / **1,536** (C4, **+7.1%** vs reg=0) | **5/5 SHA-256** (`D1 == D0 == repeat`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Qwen4-35B-A3B** *(Full BF16, v3.6 UPDATED)* | 35B-A3B Hybrid MoE (`BF16`, `106 GiB`, `1M` ctx + native MTP) | `1× GB300` (`13.4 s` load, zero overrides, `512`-row prefill default) | **348.2** code / **288.1** chat / **352.1** math (**+95%** vs v2) | **1,562–1,579** (C16, **+75%** vs v2) / **636–639** (C4) · **16,366 eff_tok/s** (16k prefill) | 100% repeat deterministic (`ef8e55efe0ca8155`) | [qwen4-35b-a3b-gb300.md](qwen4-35b-a3b-gb300.md) |
| **Qwen4-35B-A3B-FP8** *(Official FP8, v3.6 UPDATED)* | 35B-A3B Hybrid MoE (`128×128 FP8` + `BF16`, `57 GiB` + native MTP) | `1× GB300` (`11.7 s` load, zero overrides, `1024`-row prefill + `prompt_cw4` + `down_pf4`) | **340.3–370.9** code / **319.7** chat / **411.7** math (**+95–132%** vs v2) | **1,974.6** (C16, **+122%** vs v2) / **696.6** (C4) · **17,313 eff_tok/s** (16k prefill, **~2×** v3.2) | Bit-exact C1 code (`969a84718693991e`) + repeat | [qwen4-35b-a3b-gb300.md](qwen4-35b-a3b-gb300.md) |
| **Qwen3.8-Flash-Next-FP4** | Flash-Next MoE (`NVFP4` + MTP, `96 GiB`) | `1× GB300` (zero overrides; v3.6 shape-gated invariance) | **342.3–347.0** math / **308.0–318.6** code / **249.6–252.3** chat | **1,210–1,267** (C16 D1) / **969.0** (C8) | **5/5 SHA-256** (`D1 == D0 == repeat`) | [glm-5.3-and-flashnext.md](glm-5.3-and-flashnext.md) |
| **Qwen3.8-27B-NVFP4** (+ `DFlash2`) | 27B Dense (`NVFP4` + optional `DFlash2`) | `1× GB300` (`sm_103a` Swap-AB `qmmf`) | **444.9** math / **342.8** code (`DFlash2`) · **129.5** plain (**+24.7%**) | **985.7** (C16 plain, **+18.4%**) / **898.9** (`DFlash2`) | 100% SHA-256 (`DFlash2 == plain == v1`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Gemma-4-31B-it-4bit** (+ `DFlash`) | 31B Dense (`4-bit` + `DFlash`) | `1× GB300` vs `1× RTX 6000` | **393.3** math (`5.19×` `DFlash`) / **189.2** code | **711.1** (C16 plain, **+37.6%**) / **586.7** (`DFlash`) | 100% SHA-256 (`DFlash == plain`) | [gemma-4-31b-it-4bit.md](gemma-4-31b-it-4bit.md) |
| **Ricursive Ripple-65B-Preview** | 65B Looped Dense (`NVFP4`) | `1× GB300` (`sm_103a` Swap-AB `qmmf`) | **47.5** code / **42.1** math (**+16–20%**) | **226.6** (C8, **+28.3%**) / **133.8** (C4, **+31.6%**) | 100% SHA-256 repeat exact | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Thinking Machines Inkling-2-Mini** | Looped (`inkling2_loop`) | `1× RTX 6000` (fastest tier) vs `1× GB300` | **91.1** on RTX 6000 (`1.23×` vs GB300 `75.5`) | **290.5** (C8 RTX 6000) / **238.1** (C8 GB300) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |

---

## Fleet Release Receipts

- **Fleet v3.6 (Current — Shared `sm_103a` NVFP4 & FP8 MoE Kernel Rewrites):** [gb300-fleet-v36.md](gb300-fleet-v36.md)
- **Fleet v3.5 (Multi-Round Profiled & 2× Council-Audited):** [gb300-fleet-v35.md](gb300-fleet-v35.md)
- **Fleet v3.2 / v3.1 / v3.0 (Unified Native Binary, Qwen4 MTP + Batched QSA, DSV4.1 V17):** [gb300-fleet-v32.md](gb300-fleet-v32.md) · [gb300-fleet-v31.md](gb300-fleet-v31.md) · [gb300-fleet-v3.md](gb300-fleet-v3.md)
- **Fleet v2 (`sm_103a` Swap-AB Stack & Auto-ON Defaults):** [gb300-speedups.md](gb300-speedups.md)

---

## Reproducible Unified Build Command (Single Binary for `1×` & `2×` GB300 + RTX PRO 6000)

Always include **`-Dtp-nvcc`** alongside `-Dnvcc` so the fast RoCE v2 TP mailbox kernel is embedded for `TP=2` models (`Full GLM-5.3`, `Hy4-flash-FP8`, `Muse-Spark-816B`, `MiniMax-M3.1`, `Ergo 1.1T`):

```bash
zig build native \
  -Dtarget=aarch64-linux-gnu \
  -Dnvcc=/usr/local/cuda/bin/nvcc \
  -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
  -Dsm=103,120 \
  -Dnative-fp-decode=true \
  -Doptimize=ReleaseFast
```
