# GB300 (`sm_103`) v1.3.10 verification & benchmark receipt

- **Date:** 2026-12-05 UTC
- **Base upstream:** `ashhart/TensorFold` `v1.3.10` (`45aae07beacc2100ff9c72988b0d95878bd3615f`)
- **Branch:** `ronanlabs/gb300-v1.3.10` (17 files, +165/-51 lines on top of `v1.3.10`)
- **Toolchain:** Zig `0.17.0`, `nvcc` `13.2.86`, `-Dgpu=gb300 -Dtarget=aarch64-linux-gnu -Doptimize=fast` (tested both default and `-Dnative-fp-decode=true`)
- **Hardware:** Single NVIDIA DGX Station GB300 (`sm_103`, 152 SMs, 249.8 GiB HBM3e usable / 255,809 MiB total, Neoverse-V2 x72, 494 GiB Grace LPDDR5X, Ubuntu 24.04.4 LTS, CUDA driver `13020`)

## Offline & live kernel verification

- **Host unit & CUDA contract suites:** `limits.zig` (7/7), `cuda_kernels.zig` (5/5), `test-device` (32/32), `test-cuda-host` (all passing).
- **Offline `sm_103` cubin audit (`tf-cuda-test kernel-contract-limits`):** **1,408 PASS, 0 FAIL, 2 RED** (both planted controls caught), 698 N/A.
- **Live GB300 `tf-cuda-test`:** `info`, `smoke`, `graph`, `launch-ex` (clusters of 2/4, cooperative 152-block grid, 100-step PDL on stream & graph), `symbols`, `glm-exl3` (`GLM EXL3 DIRECT BYTES PASS`, worst diff 0.147 of tolerance), `nvfp4-b32`, `nvfp4-nz5` all **PASS**; `checkpoint` cleanly **SKIP**s without trapping; Nemotron `--precision checkpoint` cleanly refuses with exit 1.
- **`tensorfold-native device --rescan`:** Natively detects `GB300 250 GiB (sm_103)` and admits `CUDA, tensorfold-native 1.3.10` (`242.0 GiB` weight budget).

## Served throughput & exactness (`tools/bench_concurrent.py`)

Settings: `--tokens 256 --reps 2 --temperatures 0 --alone --serial --prompt-cache-gib 0 --no-thinking` on isolated loopback HTTP (`127.0.0.1`). Every cell below passed **100% exact token-for-token parity** (`alone`: every concurrent stream matched its solo run; `serial`: drafted output matched `"draft": false` output).

### GLM-5.3-Flash (single GB300, `--tp 1 --rank 0 --context 40960 --parallel 16`)

| Arm | Binary | Prompt | C1 tok/s | C4 agg (steady) | C16 agg (steady) | Parity (`alone` / `serial`) |
|---|---|---|---:|---:|---:|---|
| `EXL3 4bpw` default (MTP) | default | code | 137.1 | 371.3 (389.8) | 564.7 (630.6) | 32/32, 1/1 |
| `EXL3 4bpw` default (MTP) | default | chat | 118.9 | 304.2 (327.6) | 530.7 (629.0) | 32/32, 1/1 |
| `EXL3 4bpw` + `TF_GLM_MOE_DIRECT=1` | default | code | 137.4 | 357.2 (374.2) | 530.7 (588.3) | 32/32, 1/1 |
| `EXL3 4bpw` + `TF_GLM_GRAPHS=1` (MTP) | default | code | 139.1 | 374.2 (393.5) | 570.2 (639.1) | 32/32, 1/1 |
| `EXL3 4bpw` + `TF_GLM_GRAPHS=1` (MTP) | default | chat | 122.6 | 307.3 (331.4) | 537.1 (638.6) | 32/32, 1/1 |
| `EXL3 4bpw` + `DFlash2` (`--drafter-bits 0`) | default | code | 149.1 | 410.9 (439.4) | 598.6 (681.1) | 32/32, 1/1 |
| `EXL3 4bpw` + `DFlash2` (`--drafter-bits 0`) | default | chat | 136.4 | 374.2 (410.5) | 561.1 (671.6) | 32/32, 1/1 |
| `NVFP4` default (MTP) | default | code | 282.6 | 487.7 (517.2) | 660.5 (746.2) | 32/32, 1/1 |
| `NVFP4` default (MTP) | default | chat | 122.1 | 312.3 (333.1) | 526.8 (605.9) | 32/32, 1/1 |
| `NVFP4` + `TF_GLM_GRAPHS=1` | native-fp | code | 283.1 | 491.4 (521.0) | **664.9 (751.5)** | 32/32, 1/1 |
| `NVFP4` + `TF_GLM_GRAPHS=1` | native-fp | chat | 120.2 | 314.7 (335.8) | 531.8 (612.1) | 32/32, 1/1 |
| `NVFP4` + `DFlash2` (`--drafter-bits 0`) | native-fp | code | **339.1** | **521.1 (556.3)** | 623.4 (697.4) | 32/32, 1/1 |
| `NVFP4` + `DFlash2` (`--drafter-bits 0`) | native-fp | chat | 126.3 | 359.0 (386.4) | 546.9 (631.0) | 32/32, 1/1 |

### Dense & Hybrid NVFP4 models (single GB300, `--precision full`, `--context 16384 --parallel 8`)

| Model | Binary | Prompt | C1 tok/s | C4 agg (steady) | C8 agg (steady) | Parity (`alone` / `serial`) |
|---|---|---|---:|---:|---:|---|
| `Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | native-fp | code | **329.3** | 845.9 (913.0) | **1,199.2 (1,347.6)** | 16/16, 1/1 |
| `Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | native-fp | chat | 292.0 | 720.0 (803.8) | **1,187.8 (1,445.2)** | 16/16, 1/1 |
| `Qwen3.8-27B-NVFP4` (no drafter) | default | code | 76.2 | 292.5 (296.4) | 557.0 (572.7) | 16/16, 1/1 |
| `Qwen3.8-27B-NVFP4` (no drafter) | native-fp | code | 76.4 | 292.8 (296.7) | 557.4 (573.1) | 16/16, 1/1 |
| `Qwen3.8-27B-NVFP4` (no drafter) | native-fp | chat | 76.4 | 281.6 (296.6) | 512.4 (573.0) | 16/16, 1/1 |

## Findings

1. `TF_GLM_MOE_DIRECT=1` regresses EXL3 throughput on GB300 by 4–7.5% at C4/C16; leave it off.
2. `TF_GLM_GRAPHS=1` delivers a bit-exact +1–4% gain on MTP decode/verify windows.
3. `-Dnative-fp-decode=true` (`sm_103a` PTX ISA 9.2 `cvt.rn.bf16x2.e2m1x2`/`.e4m3x2`) is clean and slightly faster across NVFP4 workloads with zero parity regressions.
4. `Qwen3.8-27B-NVFP4` scales 7.5× from C1 to C8, confirming that dense C1 NVFP4 decode is currently dequant-ALU bound and a prime candidate for a future `sm_103a` `tcgen05` FP4 backend.
