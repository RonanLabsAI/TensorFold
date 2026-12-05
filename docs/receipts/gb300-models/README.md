# TensorFold for NVIDIA GB300 (`sm_103`) — Model Expansion Receipts & Recipes

> Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs on dual DGX Station GB300 workstations (`2× NVIDIA GB300 sm_103` + `2× NVIDIA RTX PRO 6000 Blackwell sm_120`, `692.6 GiB` total VRAM, dual-rail 800 Gb/s RoCE v2 RDMA).

---

## Verified Model Matrix (10 Models Live + DeepSeek-V4.1 Prep)

| Model | Params / Format | Placement | Peak C1 (tok/s) | Peak Batch (tok/s) | Parity / Determinism | Recipe & Receipts |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| **Amazon Ergo 1.1T** | 1.1T MoE (`MXFP4`, `584 GiB`) | **All 4 GPUs** (`2× GB300` + `2× RTX 6000`, `TP=2 + EP=2 + Tail`) | **23.0** code / **20.3** chat | **56.8** (C4) | 100% SHA-256 repeat & multi-run exact | [amazon-ergo-1.1t-4gpu.md](amazon-ergo-1.1t-4gpu.md) |
| **Muse-Spark-Open-816B-A42B** | 816B MoE (`EXL3 1.8bpw`) | `2× GB300` (`TP=2`, RoCE v2) | **37.1** cold / **41.0** warm | **107.4** (C4) | 100% SHA-256 repeat exact | [muse-spark-816b-tp2.md](muse-spark-816b-tp2.md) |
| **Tencent Hy4-flash-FP8** | 267 GiB, 512E, 1M ctx (`W8A16` + `DFly2`) | `2× GB300` (`TP=2`, RoCE v2, resident Engram) | **152.2** math / **128.3** code (`2.09×` DFly2) | **415.1** (C8) | 100% SHA-256 (`DFly2 == plain`, 4/4) | [hy4-flash-fp8-tp2.md](hy4-flash-fp8-tp2.md) |
| **MiniMax-M3.1-Flash** | MoE (`EXL3 3.06bpw` + `DSpark` + Vision) | `2× GB300` (`TP=2`, RoCE v2) | **95.0** code (`2.17×` DSpark) | **138.2** (C2) | 100% SHA-256 (`DSpark == plain`, 4/4) | [minimax-m3.1-flash-tp2.md](minimax-m3.1-flash-tp2.md) |
| **Gemma-4-31B-it-4bit** | 31B Dense (`4-bit` + `DFlash`) | `1× GB300` vs `1× RTX 6000` | **317.3** math (`4.41×` DFlash) | **516.8** (C16 plain) | 100% SHA-256 across all 4 runs | [gemma-4-31b-it-4bit.md](gemma-4-31b-it-4bit.md) |
| **Nemotron-3.5-Super-VL-120B** | 120B-A12B VL MoE (`NVFP4`, `--vision`) | `1× GB300` vs `1× RTX 6000` | **364.2** math / **322.6** code | **798.9** (C16) | Cross-GPU verified (`sm_103` vs `sm_120`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Nemotron-3.5-Bolt-74B** | 74B-A9B MoE (`24GB`) | `1× GB300` vs `1× RTX 6000` | **219.7** code | **872.1** (C16) | 100% SHA-256 (`sm_103 == sm_120`) | [nemotron-3.5-nvfp4.md](nemotron-3.5-nvfp4.md) |
| **Qwen3.8-27B-NVFP4** | 27B Dense (`NVFP4`) | `1× GB300` vs `1× RTX 6000` | **116.4** code (`1.28×` vs 6000) | **733.1** (C16) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Ricursive Ripple-65B-Preview** | 65B Dense (`NVFP4`) | `1× GB300` vs `1× RTX 6000` | **40.9** code (`1.53×` vs 6000) | **176.2** (C8) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **Thinking Machines Inkling-2-Mini** | Looped (`inkling2_loop`) | `1× RTX 6000` vs `1× GB300` | **91.1** on RTX 6000 (`1.23×` vs GB300!) | **290.5** (C8 RTX 6000) | 100% SHA-256 (`sm_103 == sm_120`) | [qwen38-ripple-inkling.md](qwen38-ripple-inkling.md) |
| **DeepSeek-V4.1-Flash-1017** | 552B MoE + Engram (`EXL3 2.7bpw` prep) | CPU asset prep complete | — | — | `engram-token-map.bin` verified | [deepseek-v4.1-flash-prep.md](deepseek-v4.1-flash-prep.md) |

---

## Key Architectural Takeaways

- **HBM3e bandwidth dominates large dense & frontier MoE decode:** GB300 (`sm_103`) delivers **`1.53–1.55×`** over RTX PRO 6000 (`sm_120`) on 65B dense (`Ripple-65B`), **`1.33×`** on 27B batched (`Qwen3.8-27B`), and **`2.45–3.79×`** over dual GB10 (`sm_121`) on frontier multi-node MoEs (`MiniMax-M3.1`, `Hy4-flash-FP8`).
- **Higher boost clocks win on small looped models:** On `Inkling-2-Mini`, the RTX PRO 6000 (`sm_120`) beats the GB300 (`sm_103`) by **`1.23–1.25×`** while remaining 100% SHA-256 bit-exact.
- **Bit-exact cross-architecture & speculative decoding:** Every verified speculative path (`DFlash`, `DSpark`, `DFly2`) and cross-GPU comparison (`sm_103` vs `sm_120`) produced **100% identical greedy SHA-256 outputs**.
- **Heterogeneous 4-GPU 1.1T serving works cleanly:** Combining `2× GB300` (`48` layers) + `2× RTX PRO 6000` (`16` layers via Stage 6A isolated child workers) brings **Amazon Ergo 1.1T (`584 GiB` MXFP4)** to two desktop workstations at **`23.0 tok/s`** C1 and **`56.8 tok/s`** C4.
