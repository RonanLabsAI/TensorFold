# DeepSeek-V4.1 V12 RDMA decode gather

The GB300 fixture uses SM 10.3a, 152 SMs, CUDA 13.2.51, two logical ranks, width 5,120, and mapped host pages. A host proxy emulates the data movement and publishes the same ring flags as the RDMA path. The measurements include host copies and CUDA graph replay. Cross-node RoCE latency and full-model D0/D1 hashes require a serving run.

V11 uses the original kernels from `1b354a1` and its four-slot launch configuration. V12 uses eight slots, its GB300 launch configuration, one emulated rail through 256 KiB, and two chunks from 640 KiB. The benchmark times 36 gathers per sample and reports the median of seven samples for rank 0 with early-local copy enabled.

The GB300 TP2 default uses 792 MiB of pinned payload memory per rank with 33 MiB slots. The allocation is `(1 + world) * slots * max_bytes`. Set `TF_RDMA_SLOTS` to override the slot count and `TF_RDMA_SINGLE_RAIL_BYTES` to override the whole-slot cutoff. Zero disables whole-slot writes. The peers exchange the slot count and chunk threshold at connection setup and require the same V12 layout.

## Mapped-ring graph latency

All values are µs per logical gather. Savings are V11 minus V12. Each cell shows V11 → V12 (savings).

| Type | Rows | Wire KiB | PDL off | PDL on |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 1 | 10 | 8.476 → 7.540 (+0.936) | 8.001 → 7.084 (+0.917) |
| BF16 | 2 | 20 | 8.695 → 7.554 (+1.141) | 8.225 → 7.101 (+1.124) |
| BF16 | 4 | 40 | 8.982 → 8.122 (+0.860) | 8.481 → 7.771 (+0.710) |
| BF16 | 6 | 60 | 9.071 → 8.462 (+0.609) | 8.747 → 8.284 (+0.462) |
| BF16 | 8 | 80 | 9.818 → 9.140 (+0.677) | 9.163 → 8.684 (+0.478) |
| BF16 | 16 | 160 | 11.647 → 11.591 (+0.056) | 11.421 → 10.946 (+0.476) |
| BF16 | 32 | 320 | 18.888 → 17.336 (+1.552) | 17.778 → 16.941 (+0.836) |
| BF16 | 64 | 640 | 34.618 → 28.179 (+6.439) | 32.800 → 26.942 (+5.858) |
| BF16 | 96 | 960 | 57.453 → 48.002 (+9.452) | 54.344 → 46.287 (+8.057) |
| BF16 | 128 | 1280 | 77.516 → 65.388 (+12.129) | 74.512 → 65.557 (+8.955) |
| FP32 | 1 | 20 | 8.236 → 7.581 (+0.655) | 7.780 → 7.095 (+0.685) |
| FP32 | 2 | 40 | 8.257 → 8.323 (-0.066) | 7.951 → 7.759 (+0.192) |
| FP32 | 4 | 80 | 9.164 → 9.142 (+0.021) | 9.307 → 8.725 (+0.581) |
| FP32 | 6 | 120 | 10.499 → 10.049 (+0.450) | 10.172 → 10.271 (-0.100) |
| FP32 | 8 | 160 | 11.252 → 11.459 (-0.207) | 11.363 → 11.152 (+0.211) |
| FP32 | 16 | 320 | 16.824 → 16.519 (+0.305) | 16.216 → 16.084 (+0.132) |
| FP32 | 32 | 640 | 34.223 → 27.414 (+6.809) | 32.404 → 27.122 (+5.282) |
| FP32 | 64 | 1280 | 76.252 → 63.164 (+13.087) | 72.369 → 64.370 (+7.999) |
| FP32 | 96 | 1920 | 121.279 → 102.696 (+18.583) | 117.334 → 103.708 (+13.626) |
| FP32 | 128 | 2560 | 166.447 → 145.788 (+20.660) | 162.677 → 143.632 (+19.045) |

## Chunk crossover

Each cell shows V12 unchunked → chunked in µs. The first run was neutral at 320 KiB and improved at each tested size starting at 640 KiB. The default uses the latter threshold. `TF_RDMA_CHUNK=1` lowers it to 320 KiB and `TF_RDMA_CHUNK=0` disables it.

| Type | Rows | Wire KiB | PDL off | PDL on |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 32 | 320 | 17.336 → 17.050 | 16.941 → 16.573 |
| BF16 | 64 | 640 | 32.872 → 28.179 | 32.053 → 26.942 |
| BF16 | 96 | 960 | 54.249 → 48.002 | 53.469 → 46.287 |
| BF16 | 128 | 1280 | 75.160 → 65.388 | 71.863 → 65.557 |
| FP32 | 16 | 320 | 16.519 → 16.327 | 16.084 → 16.159 |
| FP32 | 32 | 640 | 32.404 → 27.414 | 33.048 → 27.122 |
| FP32 | 64 | 1280 | 74.242 → 63.164 | 70.433 → 64.370 |
| FP32 | 96 | 1920 | 115.604 → 102.696 | 116.938 → 103.708 |
| FP32 | 128 | 2560 | 162.916 → 145.788 | 160.132 → 143.632 |

## Parity

The fixture reported `0 mismatches across 7920 outputs, 9240 wire tiles and 15840 emulated rail writes`. It checks byte-for-byte against V11 with both ranks, PDL on/off, early-local copy on/off, mixed rail and chunk modes within the same graph, and 16-byte-aligned inputs and outputs. It replays each verification graph five times and overwrites the output buffer with a sentinel before every replay.

The hash fixture uses BF16 R=64 and FP32 R=32, runs five graph replays per shape, and hashes their concatenated bytes. For each row below, V11 and V12 match with PDL off and on. Each rank contributes different outgoing bytes and sees the same gathered output.

| Byte stream | SHA-256 |
| --- | --- |
| Output, both ranks | `a2fee9571488e951f302423876eb30a56c9a4c5945d5cc066e13cd742bec2332` |
| Wire payload, rank 0 | `931a45f40bec6a10a3497e7d59752e190910052b1546ca88c034f79c2fb4a880` |
| Wire payload, rank 1 | `286c937df05560ad4cdf261dce1628cfc689ccfdea4384b78c0894b0e8fca553` |

The native RoCE loopback benchmark used two processes on one GB300 at FP32 R=1, 4, 16, 32, 64 and 128, with the default, four-slot early chunking with PDL off, and striping-only settings. Across 7,200 timed rank-local gathers, all 72 final packed and strided output checks reported `bad=0` or `bad_into=0`. Shared-GPU context scheduling dominates the loopback timings.

## Reproduction

Set `GB300_INDEX` to the device ordinal and run from the repository root.

```sh
set -o pipefail
scratch=$(mktemp -d)
git show 1b354a1:zig/kernels/cuda/dsv41/rdma_gather.cu > "$scratch/v11.cu"
nvcc -std=c++17 -O3 -arch=sm_103a -c "$scratch/v11.cu" \
  -Ddsv41_rdma_stage=v11_stage -Ddsv41_rdma_stage_bf16=v11_stage_bf16 \
  -Ddsv41_rdma_collect=v11_collect -Ddsv41_rdma_collect_into=v11_collect_into \
  -Ddsv41_rdma_collect_into_bf16=v11_collect_bf16 -o "$scratch/v11.o"
nvcc -std=c++17 -O3 -arch=sm_103a -Xcompiler=-pthread \
  zig/tests/cuda/dsv41_v12_rdma.cu zig/kernels/cuda/dsv41/rdma_gather.cu \
  "$scratch/v11.o" -o "$scratch/mapped"
export CUDA_VISIBLE_DEVICES="${GB300_INDEX:?select the GB300 ordinal}"
"$scratch/mapped"
for rank in 0 1; do
  for kind in output wire; do
    "$scratch/mapped" dump v11 "$rank" 0 "$kind" | sha256sum
    "$scratch/mapped" dump v11 "$rank" 1 "$kind" | sha256sum
    "$scratch/mapped" dump v12 "$rank" 0 "$kind" | sha256sum
    "$scratch/mapped" dump v12 "$rank" 1 "$kind" | sha256sum
  done
done
```
