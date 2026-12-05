# MiniMax-M3.1-Flash (EXL3 3.06 bpw) + DSpark + Vision on 2× DGX Station GB300 (RoCE v2 TP=2)

Reproducible multi-node serving recipe and verified throughput + bit-exactness receipts for [`Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw`](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw) (`rev c33e7a66`) running `TP=2` across **2× NVIDIA DGX Station GB300 (`sm_103`)** connected via dual-rail 800 Gb/s ConnectX-7 RoCE v2 on [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0).

## What Was Unlocked

- Added `sm_103` (GB300) admission alongside `sm_121` (GB10) in `zig/src/families/minimax_m3/cuda_native.zig` and `zig/src/server/device/support.zig`.
- Built unified ARM64 `tensorfold-native` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`.

## Reproducible 2-Node Launch Commands

```bash
# Create identical 32-byte rank authentication secret on both nodes
head -c 32 /dev/urandom | base64 > /tmp/tf-rank.key && chmod 600 /tmp/tf-rank.key

# Rank 1 (Node B, GB300)
TF_RANK_SECRET_FILE=/tmp/tf-rank.key CUDA_VISIBLE_DEVICES=1 \
NCCL_SOCKET_IFNAME=<ROCE_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
./tensorfold-native serve /models/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw \
  --tp 2 --rank 1 --master <RANK0_ROCE_IP> --master-port 29581 \
  --context 32768 --parallel 2 --prompt-cache-gib 3 --vision

# Rank 0 (Node A, GB300 — serves OpenAI HTTP API)
TF_RANK_SECRET_FILE=/tmp/tf-rank.key CUDA_VISIBLE_DEVICES=1 \
NCCL_SOCKET_IFNAME=<ROCE_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
./tensorfold-native serve /models/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw \
  --tp 2 --rank 0 --master <RANK0_ROCE_IP> --master-port 29581 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 2 --prompt-cache-gib 3 --vision
```

Add `--no-drafts` to both ranks to disable the built-in DSpark speculative drafter for parity verification.

## Verified Results (`TP=2` on 2× GB300, Greedy `temperature=0`, `seed=42`, `max_tokens=128`)

| Configuration | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C2 Agg (tok/s) | C4 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|
| **2× GB300 (`sm_103`) + DSpark + Vision + `GB300_PLAN=1` + `GRAPHS=1`** | **99.10** (**+4.3%**) | **83.07** (`84.76` rep, **+4.5–6.6%**) | **88.23** (**+3.2%**) | 123.84 (`69.8` med) | **164.74** (`47.3` med) |
| **2× GB300 (`sm_103`) + DSpark + Vision + `GB300_PLAN=1` + `GKS=8/DKS=2` + `GRAPHS=1`** | 91.94 | 80.88 | **95.66** (**+11.9%**) | 111.58 | 154.79 |
| **2× GB300 (`sm_103`) + DSpark + Vision (Stock EXL3 Plan)** | 94.98 (`2.17x`) | 79.52 (`1.78x`) | 85.50 (`1.90x`) | **138.19** (`71.3` med) | — |
| **2× GB300 (`sm_103`) Plain (`--no-drafts`)** | 43.87 | 44.63 | 45.11 | 75.32 (`37.7` med) | — |
| *Reference: 2× DGX Spark GB10 + DSpark (upstream recipe)* | *38.1–39.4* | *24.3–24.4* | *—* | *31.0–52.0* | *—* |

Adding `TF_EXL3_GB300_PLAN=1 TF_MINIMAX_GRAPHS=1` lifts C1 throughput across every prompt (+3.2% to +6.6%, reaching `99.1 tok/s` code and `84.8 tok/s` repeat chat) with `RoCE all-gather: 2 ranks, 2 HCA(s), 2 stripe(s) a peer` active and 100% deterministic repeat output (`a006c250c98eb72d`). Higher routed-expert K-splits (`TF_EXL3_EXPERT_GKS=8 TF_EXL3_EXPERT_DKS=2`) boost C1 math further (`95.66 tok/s`, +11.9%) at a tradeoff to C2/C4 batch throughput, so expert K-split overrides remain opt-in.

Compared to the published 2× DGX Spark (`sm_121`) baseline, 2× DGX Station GB300 over dual-rail RoCE delivers **2.45× higher code decode** and **3.26× higher chat decode**.

## Drafted vs. Plain SHA-256 Bit-Exact Parity

Every single prompt matched **100% bit-for-bit** between built-in DSpark speculative decoding and plain `--no-drafts` decoding:

- `code`: `6d10b4c5b6294cff` (exact match)
- `chat`: `fe95e589cf998a22` (exact match; repeat run deterministic)
- `math`: `4afd76f5bebd1a61` (exact match)
- `prefill_2k`: `3a038c36d306080c` (exact match)

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0). MiniMax-M3.1-Flash weights are under the MiniMax Community License. To our knowledge, the first TensorFold run on GB300 (receipts dated Oct 10, 2026).
