# Mistral 5 Flash (422B-A24B) on 4× NVIDIA A100 / GA100 (`sm_80`)

This fork runs **Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, ~241 GiB MXFP4)** on **4× 80 GiB NVIDIA A100 / GA100 PCIe (`sm_80`)** with **FP8 KV cache (`fp8_ds_mla`)**, **3-token MTP speculative decoding**, **Marlin MXFP4 MoE**, **Expert Parallelism (`EP=4`)**, and **routed-MoE side-stream overlap** — reaching **152 tok/s single-stream decode**, **423–472 tok/s 4-stream decode**, and **4,332–4,879 tok/s prefill** at **640K context (~840K-token KV pool)**.

### Credits
- Upstream model & vLLM fork: [`mistral/Mistral5-NemoChonk-Preview`](https://github.com/mistralai/Mistral5-NemoChonk-Preview) (base commit `16916ca`).
- A100 (`sm_80`) Triton FP8, FP16-TC MQA logits, FLA GDP, and MoE bookkeeping base: [`duggasco/Mistral5-NemoChonk-A100`](https://github.com/duggasco/Mistral5-NemoChonk-A100) (commit `a7da4ed`, originally tuned for 1× A100 running **Nano 95B-A7B**).

---

## Measured Performance (4× A100 80GB PCIe, `sm_80`, `TP=4`)

Benchmarked on `NemoChonk-Flash-422B-A24B-Preview` (`fp8_ds_mla` KV cache, `MTP K=3`, PCIe `PIX`/`PXB` P2P group, NVMe storage, unique uncached prompts):

| Configuration | `c=1` Rust | `c=1` C++20 | `c=1` Prose | `c=4` agg | ~10–11k pp | ~2.5k pp | ~30–35k pp | KV Pool | Boot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original baseline** (Humming, naive idx, `MTP=0`) | 58.5 | — | — | 176.7 | 1,394 | — | — | — | 32m *(ZFS)* |
| **Hybrid baseline** (`EP=0`, Marlin, duggasco opts, `MTP=1`, `BATCHED=8192`) | 130.7 | 145.8 | **130.7** | 414.4 | 4,052 | 2,339 | — | **935K** | 288s |
| **EP=4 only** (`EP=1`, no overlap, `BATCHED=8192`) | 127.1 | 128.4 | 109.0 | 430.9 | — | — | 4,806 | 690K | 200s |
| **Default winner (`EP=4` + Marlin overlap, `BATCHED=4096`, 640K ctx)** | **152.2** | **149.2** | 123.7 | **422.7** *(471.8 @ 8192)* | **4,332** | **2,692** | **4,879** | 840K | **175s** |

- **Correctness verified** on the default winning config: exact primes 100–150 (`101, 103, 107, 109, 113, 127, 131, 137, 139, 149`) and exact 2.3K-token needle recall exercising Sparse MQA + Marlin side-stream overlap simultaneously.
- **Note on `BATCHED=8192` + `EP=4` + overlap:** hits `471.8 tok/s` `c=4` and `4,924 tok/s` @ 34.8K pp, but the wider `EP=4` side-stream scratch buffer caps max context at ~310K (`MAX_LEN=262144`). `BATCHED=4096` keeps full **640K context** (`840K` KV pool) and is faster on `c=1` decode.

### Marlin vs Humming MXFP4 Microbenchmark (1× A100 / GA100 `sm_80`)

On `sm_80`, **Marlin MXFP4 + fused Triton `CLAMPED_RELU2_NO_MUL`** beats Humming by **1.45–2.3×** at every batch size in both `TP=4` and `EP=4`:

| Mode | Global Batch (`M`) | Marlin (`ms/layer`, ×36) | Humming (`ms/layer`, ×36) | Speedup |
|---|---:|---:|---:|---:|
| `TP=4` (`E=512, N=1792`) | 4 | **0.28** (10.1 ms) | 0.58 (21.0 ms) | **2.1×** |
| `TP=4` (`E=512, N=1792`) | 512 | **2.65** (95.4 ms) | 6.20 (223.3 ms) | **2.3×** |
| `TP=4` (`E=512, N=1792`) | 4096 | **11.29** (406.6 ms) | 17.33 (623.9 ms) | **1.5×** |
| `TP=4` (`E=512, N=1792`) | 8192 | **15.23** (548.4 ms) | 22.12 (796.4 ms) | **1.45×** |
| `EP=4` (`E=128, N=7168`) | 4 | **0.33** (12.0 ms) | 0.38 (13.8 ms) | **1.15×** |
| `EP=4` (`E=128, N=7168`) | 512 | **2.17** (77.9 ms) | 3.77 (135.7 ms) | **1.74×** |
| `EP=4` (`E=128, N=7168`) | 4096 | **4.84** (174.2 ms) | 10.57 (380.7 ms) | **2.18×** |
| `EP=4` (`E=128, N=7168`) | 8192 | **7.50** (269.9 ms) | 14.72 (529.8 ms) | **1.96×** |

---

## What This Fork Adds on Top of `duggasco/Mistral5-NemoChonk-A100`

Only 5 focused files (`+120 / -6` lines) on top of `a7da4ed`:

| File | Change |
|---|---|
| `vllm/model_executor/layers/fused_moe/activation.py` | Fused Triton `CLAMPED_RELU2_NO_MUL` kernel for Marlin MXFP4 MoE on `sm_80`. |
| `vllm/models/mistral/mistral_large5/nvidia/moe.py` | Defaults `sm_80` routed experts to `marlin` (overridable via `VLLM_ML5_SM80_MOE_BACKEND=marlin\|humming`); Hopper `sm_90` stays `humming`. |
| `vllm/model_executor/layers/sparse_attn_indexer.py` | `pack_seq_triton` `uint8` / `pad_value=0` runtime guard for mixed chunked-prefill batches on `sm_80`. |
| `vllm/models/mistral/mistral_large5/nvidia/routed_moe_overlap.py` | Unlocks side-stream routed-MoE overlap for `MarlinExperts` when `VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1`, flagging `skip_workspace_manager=True`. |
| `vllm/model_executor/layers/fused_moe/modular_kernel.py` | Grow-only persistent `_SIDE_WORKSPACES` buffer for `skip_workspace_manager` so side-stream Marlin never aliases main-stream `sparse_mqa` scratch buffers and avoids CUDA allocator fragmentation. |

---

## Quick Start (30-Second Docker Build)

No C++/CUDA compilation required — [`Dockerfile.a100`](Dockerfile.a100) overlays the Python sources onto the stock vLLM nightly image for base commit `5443de9`.

```bash
git clone https://github.com/allover326/Mistral5-Flash-NemoChonk-A100.git
cd Mistral5-Flash-NemoChonk-A100

# 1. Build (~30s once base image is pulled)
docker build -f Dockerfile.a100 -t mistral5-flash-a100:sm80 .

# 2. Serve from a local NVMe checkpoint directory (4x A100 80GB)
MODEL_SRC=/path/to/NemoChonk-Flash-422B-A24B-Preview ./scripts/serve-flash-a100.sh serve

# Status / logs / stop
./scripts/serve-flash-a100.sh status
./scripts/serve-flash-a100.sh logs
./scripts/serve-flash-a100.sh stop
```

### Key Environment Toggles (`scripts/serve-flash-a100.sh`)

| Variable | Default | Notes |
|---|---|---|
| `GPUS` | `0,1,2,3` | Pick 4 GPUs with `PIX`/`PXB` direct P2P (`nvidia-smi topo -m`) — avoid `PHB` links across the CPU root complex. |
| `EP` | `1` | Enables `--enable-expert-parallel` (`EP=4`, 128/512 wide experts per GPU). |
| `MOE_OVERLAP` | `1` | Sets `VLLM_MISTRAL_ROUTED_MOE_OVERLAP=1` to overlap routed Marlin MoE on a side CUDA stream. |
| `MOE_BACKEND` | `marlin` | `marlin` (recommended on A100) or `humming`. |
| `MAX_BATCH_TOKENS` | `4096` | Keeps full `640K` context with `EP=4` + overlap. Try `8192` with `MAX_LEN=262144` for higher `c=4` throughput. |
| `MAX_LEN` | `655360` | 640K context (`~840K`-token FP8 KV cache pool at `0.98` util). |
| `GPU_MEM_UTIL` | `0.98` | Lower slightly (e.g. `0.95` with smaller `MAX_LEN`) if you see driver pressure on tight 80GB cards. |
| `MTP` / `SPEC_K` | `1` / `3` | Built-in 3-token MTP speculative decoding (lossless). |
| `CUSTOM_AR` | `0` | Leaves `--disable-custom-all-reduce` enabled (safer/faster on PCIe A100s without NVLink). |
| `PREFILL_CG` | `[1..1408]` | Sparse piecewise prefill CUDA graphs; set `""` to reclaim ~0.3 GiB VRAM. |

> **Known note on `VLLM_MTP_DRAFT_HEAD=int4`:** On `TP=4`, the drafter LM head currently logs a warning and falls back to the shared sharded BF16 head (`tp_size != 1` guard in `mtp.py`). Because the 262K vocab is already split 4 ways across GPUs, this is a minor overhead; enabling sharded `int4` is a possible future tweak.

## Hardware Tips
- **Storage:** Keep the ~241 GiB checkpoint on local NVMe — cold boot drops from ~32 min (HDD/ZFS) to **~175 seconds**.
- **PCIe Topology:** Run `nvidia-smi topo -m` and select 4 GPUs connected via `PIX`/`PXB` rather than `PHB` for best `TP=4` AllReduce and decode latency.
- **Note on A100 prefill vs smaller-active models:** Mistral 5 Flash has **24B active parameters** across 52 layers (40 GDP + 12 sparse attention), so prefill is Tensor-Core compute bound at roughly half the tok/s of ~12B-active models on the same 4× A100s.

## License

Apache 2.0 (same as upstream `vllm` and `mistral/Mistral5-NemoChonk-Preview`).
