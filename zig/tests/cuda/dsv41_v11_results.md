# DeepSeek-V4.1 V11 dense projection measurements

The fixtures used synthetic checkpoint-shaped weights and activations on one NVIDIA GB300 (SM 10.3, CUDA 13.2.51, cuBLASLt 130300). The BF16 cases use TP=2 projection dimensions and four `wo_a` groups. The MXFP8 cases use TP=1 dimensions and test both four and eight groups. Times are CUDA event measurements of graph replay.

## Cached BF16 decode

Cells show V10 FP8 → V11 BF16 time in µs, followed by V10 → V11 weight bandwidth in TB/s. Each path rotates its weights across at least 256 MiB. The BF16 numerator counts two bytes per weight and the FP8 numerator counts one. The shared gate and up rows measure standalone GEMVs. Their production fused decode caller is in `mxfp4_experts.zig`.

| Projection | CTA K slices | M=1 | M=2 | M=4 | M=6 | M=8 |
| --- | --- | --- | --- | --- | --- | --- |
| `wq_a` | 16 | 7.340 → 5.078 / 0.893 → 2.581 | 7.380 → 5.075 / 0.888 → 2.583 | 7.459 → 5.268 / 0.879 → 2.488 | 7.547 → 5.468 / 0.868 → 2.397 | 7.643 → 5.690 / 0.857 → 2.303 |
| `wkv` | 16 | 6.984 → 3.910 / 0.375 → 1.341 | 6.984 → 3.925 / 0.375 → 1.336 | 7.027 → 4.000 / 0.373 → 1.311 | 7.067 → 4.094 / 0.371 → 1.281 | 7.125 → 4.212 / 0.368 → 1.245 |
| `wq_b+rope` | 2 | 6.330 → 9.185 / 3.313 → 4.566 | 6.346 → 9.236 / 3.305 → 4.541 | 6.374 → 9.415 / 3.290 → 4.455 | 6.452 → 9.631 / 3.250 → 4.355 | 6.687 → 9.929 / 3.136 → 4.224 |
| `wo_a` | 8 | 7.689 → 7.359 / 2.182 → 4.559 | 7.777 → 7.535 / 2.157 → 4.453 | 7.883 → 7.743 / 2.128 → 4.334 | 8.063 → 8.146 / 2.081 → 4.119 | 8.415 → 8.413 / 1.994 → 3.988 |
| `wo_b` | 4 | 9.093 → 9.395 / 2.306 → 4.464 | 9.137 → 9.576 / 2.295 → 4.380 | 9.223 → 9.623 / 2.274 → 4.359 | 9.405 → 9.720 / 2.230 → 4.315 | 9.759 → 9.832 / 2.149 → 4.266 |
| `sh_w1` | 16 | 7.169 → 4.624 / 0.823 → 2.551 | 7.202 → 4.629 / 0.819 → 2.548 | 7.284 → 4.693 / 0.810 → 2.514 | 7.361 → 4.799 / 0.801 → 2.458 | 7.443 → 4.879 / 0.792 → 2.418 |
| `sh_w3` | 16 | 7.250 → 4.622 / 0.814 → 2.552 | 7.285 → 4.640 / 0.810 → 2.543 | 7.344 → 4.680 / 0.803 → 2.521 | 7.403 → 4.762 / 0.797 → 2.477 | 7.492 → 4.857 / 0.787 → 2.429 |
| `sh_w2` | 4 | 6.630 → 4.635 / 0.890 → 2.545 | 6.771 → 4.656 / 0.871 → 2.533 | 7.054 → 4.680 / 0.836 → 2.520 | 7.205 → 4.783 / 0.819 → 2.466 | 7.372 → 4.865 / 0.800 → 2.425 |

All 64 cases across M=1–8 produced zero row differences and 0/50 repeat differences. The maximum relative RMS error against the existing BF16 streaming kernel was 0.000146108. Peak effective bandwidth was **4.566 TB/s** for `wq_b+rope` at M=1, against a 6.0 TB/s target. Fused `wq_b` RoPE and FP32 `wo_b` both took longer than V10 in the measured cases.

`TF_DS_DENSE_BF16_SMALL=0` selects the original native FP8 dispatch. The three V10 FP8 variants generated identical PTX after normalizing compiler label numbering. Model-level D0/D1 and opt-out SHA-256 hashes require a serving run.

## MXFP8 decode

For `wo_a`, cells show native FP8 / contiguous strided MXFP8 / grouped MXFP8 in µs, including preparation. The grouped fixture uses independently allocated weights and writes into an interleaved output. CUDA 13.2 returned one deterministic algorithm for each strided-batch and grouped case. The grouped descriptors accept arrays of device pointers. [NVIDIA cuBLAS documentation](https://docs.nvidia.com/cuda/archive/13.2.0/cublas/index.html#cublasltmatmul)

| Groups | M=12 | M=16 | M=32 | M=64 | M=96 | M=128 |
| --- | --- | --- | --- | --- | --- | --- |
| wo_a4 | 12.786 / 7.819 / 16.004 | 14.752 / 7.840 / 16.046 | 31.909 / 7.958 / 16.088 | 52.138 / 8.557 / 16.557 | 76.681 / 8.843 / 15.614 | 96.248 / 8.911 / 15.822 |
| wo_a8 | 23.046 / 9.601 / 21.124 | 26.888 / 9.743 / 22.137 | 49.889 / 10.203 / 22.435 | 87.468 / 9.681 / 22.520 | 129.790 / 10.168 / 17.729 | 161.290 / 10.774 / 18.396 |

TP=1 routes eight groups through one cuBLASLt matmul from M=12. Four independently allocated groups route through one cuBLASLt matmul from M=32.

The following times are V10 prepare plus MXFP8 matmul → V11 prepare plus MXFP8 matmul, using the same cuBLASLt algorithm for each comparison. Grouped rows in this table issue individual matmuls after preparation.

| Projection | M=12 | M=16 | M=32 | M=64 | M=96 | M=128 |
| --- | --- | --- | --- | --- | --- | --- |
| `wq_a` | 6.927 → 6.924 | 7.076 → 7.016 | 7.621 → 7.124 | 8.452 → 7.642 | 9.421 → 8.156 | 10.279 → 8.319 |
| `wkv` | 6.864 → 6.776 | 7.001 → 6.797 | 7.393 → 6.905 | 8.148 → 7.084 | 8.844 → 7.162 | 9.561 → 7.171 |
| `wq_b` | 8.958 → 8.969 | 9.005 → 8.998 | 9.284 → 9.276 | 9.193 → 9.048 | 8.881 → 8.596 | 8.774 → 8.523 |
| `wo_a4` | 26.458 → 22.566 | 26.778 → 22.596 | 28.623 → 22.962 | 31.416 → 24.037 | 33.828 → 24.839 | 36.893 → 25.930 |
| `wo_a8` | 52.850 → 43.477 | 53.620 → 43.524 | 57.187 → 44.241 | 62.769 → 46.628 | 67.791 → 48.596 | 73.790 → 51.229 |
| `wo_b` | 20.962 → 20.643 | 15.080 → 14.811 | 15.715 → 14.968 | 15.225 → 13.152 | 16.276 → 13.493 | 17.351 → 13.694 |
| `sh_w1` | 11.043 → 10.922 | 11.123 → 10.952 | 11.519 → 11.171 | 12.034 → 11.128 | 12.679 → 11.184 | 13.300 → 11.153 |
| `sh_w3` | 11.045 → 10.921 | 11.120 → 10.947 | 11.521 → 11.164 | 12.036 → 11.127 | 12.675 → 11.184 | 13.293 → 11.158 |
| `sh_w2` | 7.021 → 6.566 | 7.004 → 6.569 | 7.219 → 6.636 | 7.534 → 6.720 | 7.834 → 6.679 | 8.133 → 6.690 |
| `wo_a_one` | 6.524 → 6.715 | 6.658 → 6.725 | 7.127 → 6.821 | 7.836 → 6.978 | 8.479 → 7.289 | 9.242 → 7.793 |

The exhaustive fixture compared every M=12–127 output against the same rows at M=128 in 1,170 cases and reported zero differences, including the strided and grouped outputs. Each timed decode case reported 0/50 jittered repeat differences. New preparation produced byte-identical results to V10 preparation with the same algorithm.

## Shared activation preparation

Cells show packing twice / sharing input across two preparation launches / sharing input in one preparation launch, in µs. The attention input pair uses one preparation launch. The shared expert prefill reuses its input across two launches. All results matched byte for byte.

| Projection pair | M=12 | M=16 | M=32 | M=64 | M=128 | M=256 | M=512 | M=1024 | M=1664 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wq_a+wkv` | 14.285 / 13.991 / 12.724 | 14.393 / 14.042 / 12.778 | 14.611 / 14.214 / 12.959 | 14.775 / 14.237 / 13.023 | 15.580 / 14.937 / 13.707 | 22.881 / 21.833 / 20.736 | 22.270 / 20.756 / 19.945 | 23.489 / 20.221 / 19.098 | 28.974 / 24.115 / 23.257 |
| `sh_w1+sh_w3` | 21.889 / 21.608 / 20.520 | 21.862 / 21.680 / 20.553 | 22.337 / 21.860 / 20.505 | 22.246 / 21.817 / 20.670 | 22.426 / 21.993 / 21.041 | 19.223 / 18.124 / 16.878 | 20.559 / 18.836 / 17.834 | 27.702 / 25.340 / 23.321 | 48.270 / 42.854 / 40.145 |

## MXFP8 prefill

Cells show dequantization plus BF16 GEMM → activation and scale preparation plus MXFP8 GEMM, in µs. All 38 cases reported 0/50 jittered repeat differences. The production kernels reuse the existing projection scratch. Standalone KV uses BF16 dequantization. The attention input pair shares MXFP8 preparation. Standalone `wo_a` uses MXFP8 from M=512 through M=1664. The measured TP=1 `wq_b` and `wo_b` shapes use MXFP8 through M=8192.

| Projection | M=256 | M=512 | M=1024 | M=1664 |
| --- | --- | --- | --- | --- |
| `wq_a` | 12.117 → 11.620 | 13.282 → 10.138 | 16.219 → 11.857 | 20.832 → 15.671 |
| `wkv` | 53.580 → 11.505 | 9.764 → 12.281 | 10.138 → 11.688 | 12.487 → 13.540 |
| `wq_b` | 50.559 → 12.424 | 63.572 → 20.298 | 89.688 → 40.963 | 139.467 → 68.978 |
| `wo_b` | 52.233 → 14.187 | 60.705 → 26.749 | 91.312 → 47.645 | 132.862 → 69.776 |
| `sh_w1` | 20.563 → 10.390 | 19.069 → 10.299 | 23.559 → 13.645 | 38.005 → 23.709 |
| `sh_w3` | 15.990 → 9.655 | 18.810 → 10.287 | 23.764 → 13.691 | 38.183 → 23.883 |
| `sh_w2` | 16.141 → 7.429 | 17.853 → 11.958 | 25.420 → 16.029 | 37.713 → 21.608 |
| `wo_a_one` | 10.419 → 10.503 | 10.202 → 8.883 | 12.255 → 10.063 | 15.030 → 11.995 |

| Projection | M=2048 | M=4096 | M=8192 |
| --- | --- | --- | --- |
| `wq_b` | 147.223 → 75.482 | 263.038 → 155.759 | 506.669 → 303.026 |
| `wo_b` | 152.592 → 86.572 | 280.040 → 165.273 | 522.894 → 323.133 |

## Reproduction

Select the GB300 as the visible GPU. Build these fixtures from the repository root with CUDA 13.2.

```sh
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -DTF_NATIVE_FP_DECODE \
  -Izig/kernels/cuda zig/tests/cuda/dsv41_v11_bf16.cu -o dsv41_v11_bf16
nvcc -O3 -gencode arch=compute_103a,code=sm_103a -DTF_NATIVE_FP_DECODE \
  -Izig/kernels/cuda zig/tests/cuda/dsv41_v11_mxfp8.cu -lcublasLt -o dsv41_v11_mxfp8
./dsv41_v11_bf16
./dsv41_v11_mxfp8 decode
./dsv41_v11_mxfp8 check
./dsv41_v11_mxfp8 reuse
./dsv41_v11_mxfp8 prefill
./dsv41_v11_mxfp8 long wq_b
./dsv41_v11_mxfp8 long wo_b
```
