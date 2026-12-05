# TensorFold for NVIDIA GB300 (`sm_103`) — Model Expansion Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs on dual DGX Station GB300 workstations (`2× NVIDIA GB300 sm_103` + `2× NVIDIA RTX PRO 6000 Blackwell sm_120`, `692.6 GiB` total VRAM, dual-rail 800 Gb/s RoCE v2 RDMA).

---

## Verified Model Matrix (11 Models Live + GB300 Speed-Ups)

| Model | Params / Format | Placement | Peak C1 (tok/s) | Peak Batch (tok/s) | Parity / Determinism | Recipe & Receipts |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **Amazon Ergo 1.1T** | 1.1T MoE (`MXFP4`, `584 GiB`) | **All 4 GPUs** (`2× GB300` + `2× RTX 6000`, `Split52` + RoCE Mailbox + CUDA Graphs) | **25.1** code (`25.8` dec) / **23.0** repeat | **63.5** (C4, **+11.9%**) | 100% SHA-256 bit-exact vs baseline | [amazon-ergo-1.1t-4gpu.md](amazon-ergo-1.1t-4gpu.md) |
| **DeepSeek-V4.1-Flash-1017** | 552B MoE + 190 GB Engram (`EXL3 2.7bpw` + `DSpark`) | **`1× GB300`** (`191.2 GiB`) & **`2× GB300 TP=2` Native Zig** (`99.0 GiB/GPU`, `11.7 s` load!) | **281.9** math (`2×` Zig + `GB300_PLAN`) / **238.6** code / **214.4** (`1×` GB300) | **551.3** (C16) / **505.4** (C8) / **381.6** (C4) | 100% SHA-256 (`Zig == Py == plain`) | [deepseek-v4.1-flash-gb300.md](deepseek-v4.1-flash-gb300.md) |
| **Muse-Spark-Open-816B-A42B** | 816B MoE (`EXL3 1.8bpw`) | `2× GB300` (`TP=2`, RoCE v2) | **38.0** cold / **41.9** warm (`+2.3%` GB300 EXL3) | **107.4** (C4 stock) | 100% SHA-256 repeat exact | [muse-spark-816b-tp2.md](muse-spark-816b-tp2.md) |
| **Tencent Hy4-flash-FP8** | 267 GiB, 512E, 1M ctx (`W8A16` + `DFly2` + HW FP8 `sm_103a`) | `2× GB300` (`TP=2`, RoCE v2, resident Engram) | **175.5** math / **147.5** code (**+16% HW FP8**, `4.36×` vs `2× GB10`) | **494.1** (C8, **+19.0%**) | 100% SHA-256 (`HW FP8 == SW FP8 == plain`) | [hy4-flash-fp8-tp2.md](hy4-flash-fp8-tp2.md) |
| **MiniMax-M3.1-Flash** | MoE (`EXL3 3.06bpw` + `DSpark` + Vision) | `2× GB300` (`TP=2`, RoCE v2) | **99.1** code / **95.7** math (`+4–12%` GB300 EXL3 + Graphs) | **164.7** (C4) / **138.2** (C2) | 100% SHA-256 repeat exact (`DSpark == plain`) | [minimax-m3.1-flash-tp2.md](minimax-m3.1-flash-tp2.md) |
| **Gemma-4-31B-it-4bit** | 31B Dense (`4-bit` + `DFlash`) | `1× GB300` vs `1× RTX 6000` | **317.3** math (`4.41×` DFlash) | **516.8** (C16 plain) | 100% SHA-256 across all 4 runs | [gemma-4-31b-it-4bit.md](gemma-4-31b-it-4bit.md) |
| **Nemotron-3.5-Super-VL-120B** | 120B-A12B VL MoE (`NVFP4`, `--vision`) | `1× GB300` vs `1× RTX 6000` | **395.5** math / **322.6** code | **798.9** (C16) / **774.0** (C8 HW FP4) | 100% SHA-256 (`HW FP4 == SW FP4`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Nemotron-3.5-Bolt-74B** | 74B-A9B MoE (`24GB`) | `1× GB300` vs `1× RTX 6000` | **219.7** code | **872.1** (C16) | 100% SHA-256 (`sm_103 == sm_120`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Qwen3.8-27B-NVFP4** | 27B Dense (`NVFP4`) | `1× GB300` vs `1× RTX 6000` | **116.4** code (`1.28×` vs 6000) | **832.2** (C16 HW FP4) | 100% SHA-256 (`HW FP4 == SW FP4`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Ricursive Ripple-65B-Preview** | 65B Dense (`NVFP4`) | `1× GB300` vs `1× RTX 6000` | **40.9** code (`1.53×` vs 6000) | **176.6** (C8) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Thinking Machines Inkling-2-Mini** | Looped (`inkling2_loop`) | `1× RTX 6000` vs `1× GB300` | **91.1** on RTX 6000 (`1.23×` vs GB300!) | **290.5** (C8 RTX 6000) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **GB300 Speed-Up Stack** | `-Dnative-fp-decode` (`sm_103a`) + RoCE Mailbox + CUDA Graphs | Same-commit A/B across FP8 / MXFP4 / NVFP4 | **+16.3%** Hy4-FP8 / **+9.2%** Ergo 1.1T | **+20.6%** Hy4 C4 / **+11.9%** Ergo C4 | 100% SHA-256 bit-exact across all models | [gb300-speedups.md](gb300-speedups.md) |

---

## Key Architectural Takeaways

- **Hardware Blackwell FP8 pair decode (`sm_103a`, `-Dnative-fp-decode=true`) is a massive free win on FP8 MoEs:** Replacing software E4M3 unpacking with `cvt.rn.bf16x2.e4m3x2` speeds up **Tencent `Hy4-flash-FP8`** by **+15.8% to +20.6%** (`175.5` math, `494.1` C8, **`4.36×`** vs `2× GB10`) with **100% SHA-256 bit-exact parity**.
- **Single-GPU `284 GB` HBM3e swallows 552B MoE + Engram whole:** **DeepSeek-V4.1-Flash-1017** (`EXL3 2.7bpw`, `185.2 GiB` + `190 GiB` host Engram) runs on **1× GB300** (`191.2 GiB` VRAM, `65.5 GiB` free) at **`214.4 tok/s` math** (`234.2` decode) and **`261.7 tok/s` C4** — **over `2×` faster than `2× DGX Spark (GB10)` combined**.
- **Dual-HCA RoCE mailbox + CUDA Graphs unlock 1.1T workstation speed:** Stacking `Split52` + native MXFP4 decode + CUDA-graph-capturable RoCE RDMA mailbox all-gather on both `2× GB300` head and `2× RTX PRO 6000` tail lifts **Amazon Ergo 1.1T (`584 GiB`)** from `23.0` → **`25.1 tok/s` C1** (`25.8` decode) and `56.8` → **`63.5 tok/s` C4** (**+11.9%**, 100% bit-exact).
- **Higher boost clocks win on small looped models:** On `Inkling-2-Mini`, the RTX PRO 6000 (`sm_120`) beats the GB300 (`sm_103`) by **`1.23–1.25×`** while remaining 100% SHA-256 bit-exact.
