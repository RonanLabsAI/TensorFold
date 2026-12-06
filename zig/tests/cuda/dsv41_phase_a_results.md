# DeepSeek-V4.1 GB300 kernel measurements

The CUDA fixtures use synthetic inputs at the checkpoint's projection dimensions on a GB300 (sm_103a), CUDA 13.2.51, and cuBLASLt version 130300. The results cover kernel execution and CUDA graph replay. Model-level DSpark SHA-256 and inter-host network latency require a separate serving run.

## Fused BF16 RDMA

The fixture stages outgoing data and collects a prefilled peer slot in mapped host memory. It compares the original four GPU launches with the fused two. It checks both ranks, PDL enabled and disabled, and both settings for early local collection. The wire payload stays at two bytes per element. The run printed `RDMA: 0 output or wire mismatches over 4000 gathers`.

| Rows | Wire bytes per rank | Original µs | Fused µs | Saved µs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10240 | 9.044 | 7.490 | 1.554 |
| 2 | 20480 | 9.423 | 7.787 | 1.636 |
| 4 | 40960 | 9.425 | 7.926 | 1.499 |
| 6 | 61440 | 10.062 | 8.324 | 1.738 |
| 8 | 81920 | 9.804 | 8.006 | 1.799 |
| 16 | 163840 | 10.172 | 8.520 | 1.652 |
| 32 | 327680 | 11.247 | 9.708 | 1.539 |
| 64 | 655360 | 15.062 | 13.930 | 1.132 |
| 96 | 983040 | 18.596 | 17.480 | 1.115 |
| 128 | 1310720 | 21.372 | 20.575 | 0.797 |

## Small-batch FP8 and BF16 linears

Each cell shows original → optimized latency in µs / original → optimized weight bandwidth in TB/s. The graph rotates through at least 256 MiB of weights per shape. Bandwidth counts one read of the weight bytes. `wq_b` includes fused RoPE, `wo_a` runs four projections in one launch, and `wo_b` and `head` write FP32.

| Projection | M=1 | M=2 | M=4 | M=6 | M=8 |
| --- | --- | --- | --- | --- | --- |
| `wq_a` | 7.481 → 7.268 / 0.876 → 0.902 | 7.534 → 7.316 / 0.870 → 0.896 | 7.679 → 7.388 / 0.853 → 0.887 | 7.853 → 7.469 / 0.835 → 0.877 | 8.036 → 7.563 / 0.816 → 0.866 |
| `wkv` | 7.093 → 6.925 / 0.370 → 0.379 | 7.107 → 6.926 / 0.369 → 0.378 | 7.184 → 6.968 / 0.365 → 0.376 | 7.250 → 7.015 / 0.362 → 0.374 | 7.325 → 7.060 / 0.358 → 0.371 |
| `wq_b` | 9.261 → 6.015 / 2.264 → 3.486 | 9.322 → 6.030 / 2.250 → 3.478 | 9.661 → 6.088 / 2.171 → 3.445 | 10.769 → 6.198 / 1.947 → 3.383 | 11.907 → 6.514 / 1.761 → 3.220 |
| `wo_a` | 7.886 → 7.496 / 2.127 → 2.238 | 8.060 → 7.609 / 2.082 → 2.205 | 8.511 → 7.737 / 1.971 → 2.169 | 9.385 → 7.930 / 1.788 → 2.116 | 10.327 → 8.293 / 1.625 → 2.023 |
| `wo_b` | 9.629 → 9.037 / 2.178 → 2.321 | 9.711 → 9.079 / 2.160 → 2.310 | 10.080 → 9.158 / 2.080 → 2.290 | 11.159 → 9.391 / 1.879 → 2.233 | 12.387 → 9.748 / 1.693 → 2.151 |
| `head` | 121.141 → 109.280 / 5.464 → 6.057 | 119.965 → 109.369 / 5.518 → 6.052 | 121.842 → 109.760 / 5.433 → 6.031 | 137.042 → 109.787 / 4.830 → 6.029 | 153.855 → 109.787 / 4.302 → 6.029 |

Each of the 48 projection and batch-size cases reported `row/repeat 0/0 baseline_diff=0`. Every row was also run independently at M=1, and the batch ran 50 more times. All 48 optimized timings improved. The BF16 head reached 6.029–6.057 TB/s. FP8 peaked at 3.486 TB/s. The scalar warp prototype, available via `GEMV_SCALAR=1`, was slower for the larger batches.

## cuBLASLt MXFP8

The checkpoint's 32×32 UE8M0 codes are broadcast into cuBLASLt's tiled `VEC32_UE8M0` layout. The prepare kernel quantizes BF16 activations and packs both scale tensors into existing scratch. Timings include this kernel and use CUDA graphs with the same weights on each replay. Each cell shows cached BF16 / MXFP8 / uncached native FP8 µs. Grouped BF16 in this fixture is four individual calls.

| Projection | M=12 | M=16 | M=32 | M=64 | M=96 | M=128 |
| --- | --- | --- | --- | --- | --- | --- |
| `wq_a` | 5.384 / 6.924 / 9.619 | 6.800 / 7.081 / 10.618 | 6.203 / 7.621 / 16.831 | 5.906 / 8.460 / 28.007 | 6.737 / 9.425 / 41.140 | 7.783 / 10.283 / 51.720 |
| `wkv` | 3.931 / 6.860 / 7.357 | 4.072 / 7.001 / 7.488 | 3.984 / 7.398 / 11.852 | 4.179 / 8.163 / 15.956 | 5.779 / 8.845 / 23.353 | 5.809 / 9.565 / 27.786 |
| `wq_b` | 4.467 / 6.905 / 14.875 | 4.265 / 6.921 / 17.221 | 4.491 / 7.075 / 44.290 | 4.734 / 6.783 / 65.448 | 5.117 / 6.518 / 97.883 | 5.106 / 6.481 / 121.399 |
| `wo_a_one_group` | 4.796 / 6.531 / 7.530 | 4.857 / 6.660 / 8.065 | 4.670 / 7.130 / 11.852 | 4.079 / 7.840 / 18.098 | 7.260 / 8.472 / 26.007 | 5.963 / 9.243 / 31.991 |
| `wo_b` | 5.364 / 9.015 / 16.040 | 5.388 / 9.077 / 18.757 | 6.451 / 9.434 / 39.757 | 7.325 / 9.927 / 67.071 | 6.881 / 10.413 / 100.247 | 6.822 / 10.939 / 125.348 |
| `wo_a_grouped` | 19.128 / 26.657 / 12.993 | 19.381 / 27.066 / 14.946 | 18.660 / 28.807 / 32.653 | 16.310 / 31.487 / 52.585 | 28.026 / 33.886 / 77.324 | 23.788 / 36.904 / 96.949 |

All 36 cases reported zero output differences in 100 jittered runs per case. Cosine similarity against dequantized-BF16 cuBLASLt ranged from 0.99963590 to 0.99965747, with maximum absolute errors from 11.5 to 18.8083 on the synthetic fixture. Narrow projections used four compute-type splits. Wide projections used one split and the NONE reduction scheme.

`TF_DS_DENSE_MXFP8=1` opts in to MXFP8 for single projections from 12 through 128 rows and groups from 64 through 128 rows. It skips automatic creation of the dense BF16 cache and retains the existing fallback for ineligible projections or unavailable cuBLASLt plans. At M=8, replacing native FP8 with cached BF16 changed 16 outputs for `wq_a`, 10 for `wkv` and 40,792 for FP32 `wo_b`. The current `bf16_min_m=12` remains the default.

## Reproduction

From the repository root, compile each fixture with CUDA 13.2 and run the binaries on the GB300.

```sh
nvcc -O3 -gencode arch=compute_103a,code=sm_103a \
  zig/tests/cuda/dsv41_rdma_bf16.cu zig/kernels/cuda/dsv41/rdma_gather.cu \
  zig/kernels/cuda/dsv41_ops.cu -o dsv41_rdma_bf16
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -DTF_NATIVE_FP_DECODE \
  -Izig/kernels/cuda zig/tests/cuda/dsv41_gemv.cu -o dsv41_gemv
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -DTF_NATIVE_FP_DECODE \
  -Izig/kernels/cuda zig/tests/cuda/dsv41_mxfp8_probe.cu -lcublasLt -o dsv41_mxfp8_probe
```
