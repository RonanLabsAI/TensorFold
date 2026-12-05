# GB300 (`sm_103`) Stage 3a + 3b Grace EXL3 Expert Spillover Receipt

- **Date:** 2026-12-05 UTC
- **Base:** `v1.3.10-gb300` (`088422cec`) + Stage 3a (`969471879`) + Stage 3b (`daec91a9a`)
- **Branch:** `ronanlabs/gb300-stage3-grace`
- **Toolchain:** Zig `0.17.0`, `nvcc` `13.2.86`, `-Dgpu=gb300 -Dnative-fp-decode=true -Dtarget=aarch64-linux-gnu -Doptimize=fast`
- **Hardware:** Single NVIDIA DGX Station GB300 (`sm_103`, 152 SMs, 250 GiB HBM3e / 256,703 MiB total, Neoverse-V2 x72, 494 GiB Grace LPDDR5X, NVLink-C2C, Ubuntu 24.04.4 LTS, CUDA driver `13020`)
- **CUDA kernel changes:** **0** (100% pure Zig loader/placement change using TensorFold's existing per-expert EXL3 pointer tables)

## Mechanism

- **Stage 3a (`TF_GLM_EXPERT_HOST_LAYERS=N`):** Maps the tail `N` backbone MoE layers' EXL3 routed trellis slabs into pinned, device-mapped Grace LPDDR5X (`HostBuffer.allocMapped` + `cuMemHostGetDevicePointer_v2`) while keeping pointer tables (`gt_ptrs`/`ut_ptrs`/`dt_ptrs`), Hadamard scales (`suh`/`svh`), width tables (`k2`), attention, KV cache, and the MTP draft head in HBM3e.
- **Stage 3b (`TF_GLM_EXPERT_PROFILE=profile.bin` + `TF_GLM_EXPERT_RECORD=profile.bin`):** Records live backbone MoE router pick counts into a compact `TFEXP001` binary (`157 KiB` for 78 layers × 256 experts), then globally ranks all `(layer, expert)` pairs ascending by pick frequency. Spills only the globally coldest `N × experts` into mapped Grace slabs while keeping the hottest ~75% in HBM3e via per-layer dual slabs (HBM + Grace) wired into the existing per-expert pointer tables.

## Offline & Refusal Gate Verification

- `zig build test-cuda-host`: **all 569/569 steps PASS**, including `cuda_host_experts.zig` (plan selection, `TFEXP001` encode/decode/validation, per-expert `spilledBytes`, host `MemAvailable` headroom check), `cuda_upload_owner.zig` (`keepHost` failing-allocator ownership test), and `cuda_exl3_test.zig` (whole-layer and partial hot/cold dual-slab byte/pointer equivalence).
- Live refusal gates on GB300:
  - `TF_GLM_EXPERT_HOST_LAYERS=1` on NVFP4 checkpoint → exits 1 before CUDA allocation (`TF_GLM_EXPERT_HOST_LAYERS spills EXL3 routed expert trellises only; this checkpoint is not EXL3`).
  - `TF_GLM_EXPERT_HOST_LAYERS=99` on EXL3 checkpoint → exits 1 before CUDA allocation (`TF_GLM_EXPERT_HOST_LAYERS exceeds the checkpoint's loaded MoE layers`).

## 1. Bit-Exactness & Speedup vs All-HBM (`GLM-5.3-Flash-EXL3-4bpw`, 167 GiB)

All evaluations use **completely held-out prompts** (zero overlap with the 4 calibration prompts; `temperature=0`, `max_tokens=128`, `--tp 1 --rank 0 --context 8192 --parallel 1 --prompt-cache-gib 0 --no-thinking`).

Calibration profile (`4` prompts, `3,868` tokens, `1.30M` MoE picks): coldest **23.8%** of experts (`2,880 / 12,096`) held only **3.79%** of calibrated picks.

| Configuration | HBM Used | Mapped Grace | Code (`128 tok`) | Chat (`128 tok`) | Greedy Parity vs All-HBM |
|---|---:|---:|---:|---:|---|
| All-HBM baseline (`host_layers=0`) | `172,730 MiB` | `0 GiB` | `127.2 tok/s` | `108.2 tok/s` | baseline |
| Stage 3a (`host_layers=10`, tail layers 35–44) | `138,170 MiB` | `33.75 GiB` | `73.5 tok/s` | `64.4 tok/s` | **100% byte-exact** |
| **Stage 3b** (`host_layers=10`, hot/cold profile) | `138,170 MiB` | `33.75 GiB` | **`118.6 tok/s`** (**`1.61×` vs 3a**, **93.2% of HBM**) | **`94.8 tok/s`** (**`1.47×` vs 3a**, **87.6% of HBM**) | **100% byte-exact** |

## 2. Full GLM-5.3 EXL3 2.75bpw (`272.7 GiB`, 78 layers, 256 experts, MTP) on ONE GB300

Single 250 GiB GB300 (`--tp 1 --rank 0 --parallel 1 --prompt-cache-gib 0 --no-thinking`, all 3 logical shares in one process). Evaluation uses **completely held-out prompts** (Rust LRU cache code, MoE architecture chat, 1,949-token prefill; zero overlap with the 8 calibration prompts).

Calibration profile (`profiles/glm53_cal_v1.bin`, `157 KiB`, 8 diverse prompts, `5,319` tokens, `3.19M` MoE picks, recorded in `66.8s`):
- Coldest `16` layers-eq (`4,096 / 19,200`, `21.3%`) → **`4.95%`** of picks
- Coldest `19` layers-eq (`4,864 / 19,200`, `25.3%`) → **`6.66%`** of picks
- Coldest `22` layers-eq (`5,632 / 19,200`, `29.3%`) → **`8.57%`** of picks
- Coldest `25` layers-eq (`6,400 / 19,200`, `33.3%`) → **`10.70%`** of picks

| Configuration | Context | HBM Used (total) | Mapped Grace | Load (warm) | Code Decode (`256 tok`) | Chat Decode (`256 tok`) | 2K Prefill (`1,949 tok`) | Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Stage 3a (`host_layers=19`, `graphs=0`) | `8,192` | `243,194 MiB` | `58.78 GiB` | `209s` cold | `24.8 tok/s` | `21.6 tok/s` | `945 tok/s` (`18.7` dec) | baseline |
| Stage 3a (`host_layers=19`, `graphs=1`) | `8,192` | `243,194 MiB` | `58.78 GiB` | `137s` | `24.8 tok/s` | `21.6 tok/s` | `945 tok/s` (`18.7` dec) | **100% byte-exact** |
| Stage 3a (`host_layers=19`, `graphs=1`) | `32,768` | `250,150 MiB` | `58.78 GiB` | `138s` | `24.8 tok/s` | `21.5 tok/s` | `945 tok/s` (`18.7` dec) | **100% byte-exact** |
| **Stage 3b** (`host_layers=19`, hot/cold, `graphs=1`) | `8,192` | `245,300 MiB` | `56.92 GiB` | `137s` | **`33.9 tok/s` (`1.37×`)** | **`27.2 tok/s` (`1.26×`)** | **`1,019 tok/s`** (`24.4` dec, `1.31×`) | **100% byte-exact** |
| **Stage 3b** (`host_layers=19`, hot/cold, `graphs=1`) | **`32,768`** | `252,256 MiB` | `56.92 GiB` | `137s` | **`33.9 tok/s` (`1.37×`)** | **`27.3 tok/s` (`1.26×`)** | **`1,019 tok/s`** (`24.5` dec, `1.31×`) | **100% byte-exact** |
