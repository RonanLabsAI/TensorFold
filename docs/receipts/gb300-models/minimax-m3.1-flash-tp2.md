# MiniMax-M3.1-Flash (EXL3 3.06 bpw) + DSpark + Vision on 2× DGX Station GB300 (RoCE v2 TP=2)

Reproducible multi-node serving recipe and verified Fleet v2 throughput + bit-exactness receipts for [`Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw`](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw) (`rev c33e7a66`) running `TP=2` across **2× NVIDIA DGX Station GB300 (`sm_103a`)** connected via dual-rail 800 Gb/s ConnectX-7 RoCE v2 on [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0).

## What Was Unlocked & Auto-Enabled in Fleet v2

- Added `sm_103` (GB300) admission alongside `sm_121` (GB10) in `zig/src/families/minimax_m3/cuda_native.zig` and `zig/src/server/device/support.zig`.
- **Auto-ON GB300 defaults (zero overrides required):**
  - `TF_EXL3_GB300_PLAN` now auto-enables on `sm_103` in `zig/src/cuda/exl3.zig` (`TF_EXL3_GB300_PLAN=0` restores the stock 48-SM plan and exact stock hashes).
  - `TF_MINIMAX_GRAPHS` now auto-enables on `sm_103` in `zig/src/families/minimax_m3/cuda_graphs.zig` (`TF_MINIMAX_GRAPHS=0` opts out).
  - Dual-HCA RoCE RDMA writes (`RoCE all-gather: 2 ranks, 2 HCA(s), 2 stripe(s) a peer, shards up to 4096 KiB`) engage automatically when `TF_TP_ROCE_FAST=1`.
- Built unified ARM64 `tensorfold-native` with `-Dsm=103,120 -Dnative-fp-decode=true -Doptimize=ReleaseFast`.

## Reproducible 2-Node Launch Commands (Zero GB300 Tuning Overrides)

```bash
# Create identical 32-byte rank authentication secret on both nodes
head -c 32 /dev/urandom | base64 > /tmp/tf-rank.key && chmod 600 /tmp/tf-rank.key

# Rank 1 (Node B, GB300)
TF_RANK_SECRET_FILE=/tmp/tf-rank.key CUDA_VISIBLE_DEVICES=1 \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
NCCL_SOCKET_IFNAME=<ROCE_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
./tensorfold-native serve /models/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw \
  --tp 2 --rank 1 --master <RANK0_ROCE_IP> --master-port 29581 \
  --context 32768 --parallel 4 --prompt-cache-gib 3 --vision

# Rank 0 (Node A, GB300 — serves OpenAI HTTP API)
TF_RANK_SECRET_FILE=/tmp/tf-rank.key CUDA_VISIBLE_DEVICES=1 \
TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
NCCL_SOCKET_IFNAME=<ROCE_IFACE> NCCL_IB_HCA=mlx5_0,mlx5_1 NCCL_IB_GID_INDEX=3 NCCL_IB_DISABLE=0 \
TENSORFOLD_MEMORY_RESERVE_GIB=3 \
./tensorfold-native serve /models/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.06-bpw \
  --tp 2 --rank 0 --master <RANK0_ROCE_IP> --master-port 29581 \
  --host 127.0.0.1 --port 8081 --context 32768 --parallel 4 --prompt-cache-gib 3 --vision
```

Add `--no-drafts` to both ranks to disable the built-in DSpark speculative drafter for parity verification. Pass `TF_EXL3_GB300_PLAN=0` to reproduce exact stock 48-SM split-K hashes.

## Verified Results (`TP=2` on 2× GB300, Greedy `temperature=0`, RoCE v2)

| Configuration | C1 Code (tok/s) | C1 Chat (tok/s) | C1 Math (tok/s) | C2 Agg (tok/s) | C4 Agg (tok/s) |
|---|---:|---:|---:|---:|---:|
| **Fleet v2 (`sm_103a`, Auto-ON `GB300_PLAN` + `GRAPHS`, `256` tok, zero overrides)** | `84.66` | `72.62` (`72.64` rep) | **`95.97`** (`100.9` dec, **+12.2%**) | `98.62` | `142.02` |
| **v1 `GB300_PLAN=1` + `GRAPHS=1` (`128` tok)** | **`99.10`** (**+4.3%**) | **`83.07`** (`84.76` rep, **+4.5–6.6%**) | `88.23` (**+3.2%**) | `123.84` (`69.8` med) | **`164.74`** (`47.3` med) |
| *v1 Stock EXL3 Plan (`128` tok)* | *94.98* (`2.17×`) | *79.52* (`1.78×`) | *85.50* (`1.90×`) | *138.19* (`71.3` med) | *—* |
| *v1 Plain (`--no-drafts`, `128` tok)* | *43.87* | *44.63* | *45.11* | *75.32* (`37.7` med) | *—* |
| *Reference: 2× DGX Spark GB10 + DSpark (upstream recipe)* | *38.1–39.4* | *24.3–24.4* | *—* | *31.0–52.0* | *—* |

*Note on `256`-token vs `128`-token runs:* MiniMax's thinking chain changes speculative draft acceptance rate across longer 256-token completions (`accepted=171/518` on math → **`95.97 tok/s` E2E / `100.9 tok/s` decode**; `157/354` on code; `137/675` on chat). Model load takes **`49.0 s`** (`84.68 GiB`/GPU, `158.5 GiB` free per GB300 at `32,768` ctx, 4 streams).

## Determinism & Bit-Exact Parity

- **Fleet v2 (`256` tok, auto-ON `GB300_PLAN` + `GRAPHS`):** 100% repeat deterministic (`code`: `d0420a0eac5f9a88`, `chat`: `83bd2a78b414c36e` repeat exact, `math`: `619e66ac187fe526`).
- **Stock 48-SM plan (`TF_EXL3_GB300_PLAN=0`, `128` tok, `DSpark == Plain`):** 100% bit-exact (`code`: `6d10b4c5b6294cff`, `chat`: `fe95e589cf998a22`, `math`: `4afd76f5bebd1a61`, `prefill_2k`: `3a038c36d306080c`).

## Attribution

Built on Ash Hart's [TensorFold](https://github.com/RonanLabsAI/TensorFold) (Apache-2.0) by RonanLabs. MiniMax-M3.1-Flash weights are under the MiniMax Community License.
