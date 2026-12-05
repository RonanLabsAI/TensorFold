# TensorFold on NVIDIA DGX Station GB300 — Stage 3c Receipts

**Heterogeneous 2-GPU Layer Pipeline (`GB300 sm_103 + RTX PRO 6000 sm_120`, zero Grace spillover, 100% SHA-256 byte-exact parity)**

Built on [Ash Hart's TensorFold](https://github.com/ashhart/tensorfold) (`v1.3.10`, Apache-2.0).

---

## Hardware & Build

- **System:** Single NVIDIA DGX Station GB300 (driver `595.99.02`, `NVreg_CoherentGPUMemoryMode=driver`)
  - **Primary GPU:** NVIDIA GB300 (`sm_103`, `250.7 GiB` / `256,703 MiB` HBM3e)
  - **Tail GPU:** NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`sm_120`, `95.6 GiB` / `97,887 MiB` GDDR7)
- **Model:** Full `GLM-5.3` EXL3 2.75bpw (`Mia-AiLab/GLM-5.3-EXL3-2.75bpw-TensorFold`, `272.7 GiB`, 78 layers, 256 routed experts, sparse DSA indexers, MTP)
- **Build:** Multi-SM ARM64 binary (`-Dsm=103,120 -Dnative-fp-decode=true -Dtarget=aarch64-linux-gnu -Doptimize=ReleaseFast`)

---

## Architecture

On DGX Station GB300 under driver-managed coherent memory (CDMM), NVIDIA's CUDA driver refuses `cuInit` (`802 CUDA_ERROR_SYSTEM_NOT_READY`) when a single OS process exposes both the coherent C2C GB300 and a discrete PCIe RTX PRO 6000.

Stage 3c solves this cleanly in a single user command:

1. **Auto-spawned isolated tail worker (`--glm-tail-worker`):** Primary process stays bound to the GB300 (`layers 0..from-1 + embed + final norm + lm_head + MTP`); `cuda_tail.zig` auto-spawns a child worker bound solely to `TF_GLM_TAIL_DEVICE` (`CUDA_VISIBLE_DEVICES=<tail_device>`) holding `layers from..77`.
2. **Zero-copy POSIX `/dev/shm` activation hop + pipe sync:** Only `[R, 6144]` bf16 hidden states cross between GPUs (`24 KiB` on decode, `24 MiB` on 2K prefill), with ~10 us IPC overhead per pass.
3. **Sparse-indexer boundary enforcement:** Full GLM-5.3 shares sparse-attention indexers in 4-layer blocks (layers `0, 1, 2, 6, 10, ..., 58, 62, 66, 70, 74` compute their own indexer). `TF_GLM_TAIL_FROM` fails closed unless it starts on an indexer-computing layer, keeping every shared-indexer block local to one GPU.
4. **Physical GPU UUID check:** Worker compares `cuDeviceGetUuid_v2` against the primary GPU and fails closed (`TailSameDevice`) if both resolve to the same physical card.
5. **Exact 3-share summation order:** All three shares execute together on each GPU in identical share order, preserving 100% bit-exact parity across heterogeneous `sm_103` + `sm_120` silicon.

---

## Usage

```bash
# Balanced split (layers 0..57 on GB300, 58..77 on RTX PRO 6000) — fits up to 64K context or --parallel 8 at 8K:
TF_GLM_TAIL_DEVICE=0 TF_GLM_TAIL_FROM=58 \
  ./tensorfold-native serve /path/to/GLM-5.3-EXL3-2.75bpw-TensorFold \
  --tp 1 --device 0 --no-thinking --context 65536 --parallel 1 --prompt-cache-gib 0 --port 8080

# Tighter tail split (layers 0..61 on GB300, 62..77 on RTX PRO 6000):
TF_GLM_TAIL_DEVICE=0 TF_GLM_TAIL_FROM=62 \
  ./tensorfold-native serve /path/to/GLM-5.3-EXL3-2.75bpw-TensorFold \
  --tp 1 --device 0 --no-thinking --context 8192 --parallel 1 --prompt-cache-gib 0 --port 8080
```

*(Note: on DGX Station GB300, `/etc/cuda-gpu-select/env` sets `CUDA_VISIBLE_DEVICES=1` in the parent shell, so `--device 0` is the GB300 and `TF_GLM_TAIL_DEVICE=0` opens physical PCI device 0 — the RTX PRO 6000 — in the isolated worker.)*

---

## Verified Results — Full GLM-5.3 EXL3 2.75bpw (`272.7 GiB`)

All runs measured on the exact same held-out prompts (`temperature=0`, `--no-thinking`, greedy decode, zero overlap with Stage 3b's calibration prompts):

| Stage | Placement | Context | GB300 VRAM | RTX 6000 VRAM | Grace Spill | Code decode | Chat decode | 2K Prefill -> Decode | SHA-256 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **3a** | 1x GB300 + 19 layers Grace | 8K | 243,194 MiB | 0 MiB | 58.78 GiB | 24.8 tok/s | 21.6 tok/s | 945 -> 18.7 tok/s | Golden baseline |
| **3b** | 1x GB300 + hot/cold Grace (`glm53_cal_v1`) | 8K | 245,300 MiB | 0 MiB | 56.92 GiB | 33.9 tok/s | 27.3 tok/s | 1,019 -> 24.5 tok/s | **100% byte-exact** |
| **3c (`tail62`)** | GB300 (`0..61`) + 6000 (`62..77`) | 8K | 243,714 MiB | 65,633 MiB | **0 GiB** | **36.3 tok/s** | **28.5 tok/s** | 964 -> **26.7 tok/s** | **100% byte-exact** |
| **3c (`tail58`)** | GB300 (`0..57`) + 6000 (`58..77`) | 8K | 228,756 MiB | 80,593 MiB | **0 GiB** | **36.3 tok/s** | **28.5 tok/s** | 950 -> **26.7 tok/s** | **100% byte-exact** |
| **3c (`tail58`)** | GB300 (`0..57`) + 6000 (`58..77`) | **64K** | 241,008 MiB | 84,939 MiB | **0 GiB** | **36.3 tok/s** | **28.5 tok/s** | 948 -> **26.7 tok/s** | **100% byte-exact** |

*(Stage 3c results above are measured with CUDA graphs disabled in Phase 1; Stage 3b had CUDA graphs enabled.)*

### SHA-256 Byte-Exact Parity Across Heterogeneous Silicon (`sm_103` + `sm_120`)

Every held-out prompt produced identical UTF-8 output bytes across Stage 3a, Stage 3b, Stage 3c (`tail62` 8K), Stage 3c (`tail58` 8K), and Stage 3c (`tail58` 64K):

| Prompt | `prompt_tokens` | `completion_tokens` | SHA-256 prefix (3a == 3b == 3c-62 == 3c-58-8K == 3c-58-64K) |
|---|---:|---:|---|
| `code` (Rust LRU cache) | 51 | 256 | `9bba153d1c94623e` |
| `chat` (MoE + KV + MTP) | 45 | 256 | `c7cbdee1bf8d346c` |
| `prefill2k` (2K summary) | 1949 | 53 | `839e9b75f4fff462` |

### Refusal Gates Verified

- `TF_GLM_TAIL_FROM=59` (shared sparse-indexer layer): exits `1` before allocation (`TF_GLM_TAIL_FROM must name a loaded MoE layer that computes its own sparse indexer`).
- `TF_GLM_TAIL_DEVICE=1` (resolving to the same physical GB300 UUID as `--device 0`): exits `1` cleanly (`TF_GLM_TAIL_DEVICE cannot be the same GPU as the primary --device`).
- Multi-stream capacity on `tail58` at 8K: `--parallel 8` runs cleanly (`agg_decode = 31.03 tok/s` across 8 concurrent streams; single-stream-per-pass due to 3 held shares at `--tp 1`, motivating Stage 4 direct `TP=2` across 2x GB300).
