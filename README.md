<div align="center">

# Serving Kimi K3.1 (2.8T MoE) on 24× A800 — k31q + DFlash2 + Pipeline Parallelism

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

![GPU](https://img.shields.io/badge/GPU-24%C3%97A800--80G-2f6fdb) ![Context](https://img.shields.io/badge/context-393K_tokens-0f9d58) ![Throughput](https://img.shields.io/badge/peak_633_tok%2Fs_total_(c16)-e8710a) ![License](https://img.shields.io/badge/license-MIT-blue)

A production recipe, patch set and benchmark discipline for serving **Moonshot AI's Kimi K3.1** on A800 (SM80) nodes that the official MXFP4 deployment path cannot support — including speculative decoding over pipeline parallelism, which upstream explicitly does not support yet.

Structured as: **the problem → the missing pieces → what we built → the data → validate it yourself.**

</div>

---

## TL;DR

All numbers below are the **24-GPU production config** (TP8×PP3, 3 nodes, layer split 39/39/15), measured Dec 24 against the live service — raw `bench-results/c01–c20.json` retained on the cluster.

| Metric | Value (24-GPU production) |
|---|---|
| Single-stream decode | **35.7 tok/s** short-prompt (DFlash2) · peak **64.8 tok/s** per-request decode @128K context |
| Aggregate, 16-way (peak) | **118.4 tok/s** output / **633 tok/s** total (in+out) |
| Aggregate, 20-way steady | **115.2 / 616 tok/s** · median TTFT 2.7 s |
| Long context | **393K** — needle-verified @ 384K |
| Long-context TTFT | 64K cold **22.3 s** · 262K (131K uncached) **62.9 s** |
| Quality | **MMLU 5-shot 90.70%±1.20** (lm-eval) · AIME 2025 **96.7%** (sample-averaged) |

Which knob actually moves throughput was established in a same-round A/B tuning campaign on the 16-GPU 2-node config (Dec 16–21, peak 267.8 tok/s output at 16-way) — the step-by-step record, including reverted candidates, lives in [`docs/tuning-log.md`](docs/tuning-log.md). The 16-GPU and 24-GPU configs are not directly comparable; every claim above is tagged to the config it was measured on.

![Throughput vs concurrency](assets/throughput-concurrency.svg)

## 1 · The problem

Three upstream gaps stack up when you try to serve Kimi-K3-class MoE (93 layers, 896 experts, hybrid KDA + MLA) on Ampere:

1. **The official checkpoint doesn't fit and wouldn't run anyway.** The MXFP4 release is ~1.56 TB — more than 16× A800-80G (1.28 TB VRAM) once a KV pool is considered — and its kernels are gated to Hopper/Blackwell (SM90/SM120).
2. **Pipeline parallelism × speculative decoding is unsupported.** PP is the natural sharding for 16–24 cards across 2–3 nodes, but upstream (vLLM ≤ 0.15, documented) disables speculative decoding under PP, and the draft-over-PP question is still open ([vllm-project/vllm#63158](https://github.com/vllm-project/vllm/issues/63158)). Without it, the draft model adds latency instead of throughput.
3. **bf16 KV caps the pool.** bf16 KV cache holds ~1.38M tokens cluster-wide — the ceiling on concurrency before any tuning starts.

| | Official MXFP4 path | This repo (k31q v2) |
|---|---|---|
| Weights on disk | ~1,561 GB | **~691 GB** |
| Fits 16× A800-80G | ✗ | **✓** (KV pool 20 GiB/GPU + 160 GiB CPU offload) |
| SM80 kernels | ✗ (gated SM90/SM120) | **✓** backported marlin MoE + MLA attention |
| Speculative decoding | ✗ over PP (unsupported ≤0.15) | **✓** DFlash2 draft (n=4, block rejection) on the PP last stage |
| Max context | — | **393,216 tokens** |

![Cluster topology](assets/architecture.svg)

### Production evolution

| Phase | Topology | Period | Role |
|---|---|---|---|
| Tuning campaign | TP8×PP2, 2 nodes, **16 GPUs** | Dec 16 → Dec 21 | same-round A/B selection of every production knob (peak 267.8 tok/s @ 16-way); record in [`docs/tuning-log.md`](docs/tuning-log.md) |
| **Current production** | TP8×PP3, 3 nodes, **24 GPUs**, layer split 39/39/15 | Dec 21 → now | live serving; concurrency curve (35.7→633 tok/s), long-context TTFT (64K 22.3 s / 262K 62.9 s) measured here |

The extra node buys KV-pool headroom (20 GiB × 24) for the 20-way steady workload; the same patch set and the same tuning recipe serve both configs unchanged.

## 2 · The missing pieces

None of these exist upstream in a form Ampere can use; each had to be closed by a patch:

- **SM80 MoE + attention kernels.** marlin MoE gate is `SM90/SM120`-only; MLA extend/decode kernels (including the `Lk == 160` head-dim branch) need SM80 geometry fixes.
- **fp8 KV for MLA on Ampere.** The `fp8_ds_mla` layout is *storage-only* — pages dequantize on load, no native fp8 arithmetic needed — but no SM80 path ships. The same argument is being made engine-side for vLLM in [vllm-project/vllm#59016](https://github.com/vllm-project/vllm/issues/59016) (RFC: software-dequant fp8 KV for MLA on sm80/sm86).
- **Speculative decoding that survives PP.** Draft-model micro-batching under PP mis-slices per-request draft tokens (`num_draft_tokens_per_req`); CUDA graph capture only covers batch 1 by default.
- **Ops glue.** Port-release races, orphan containers, ready-checks that don't check readiness — none of it glamorous, all of it load-bearing.

## 3 · What we built

12 patches against the SGLang 0.5.23 PyPI wheel, all in [`patches/`](patches/):

| Patch | ~Lines | What it does |
|---|---:|---|
| `srt_mem_cache_memory_pool.py` | 3,944 | hybrid KDA+MLA KV/state pool, fp8_ds_mla, offload tiers |
| `srt_models_kimi_k3.py` | 3,365 | K3.1 model wiring: 24 gated-MLA + 69 KDA layers |
| `srt_arg_groups_overrides.py` | 3,122 | new-model argument surface |
| `kernels_ops_attention_extend_attention.py` | 1,324 | MLA prefill geometry on SM80 |
| `kernels_ops_attention_decode_attention.py` | 1,201 | MLA decode incl. Lk==160 branch |
| `srt_layers_quantization_mxfp4.py` | 1,208 | MXFP4 MoE marlin path |
| `srt_configs_model_config.py` | 1,625 | register the `kimi_k31` architecture |
| `srt_multimodal_processors_kimi_k3.py` | 144 | vision processor |
| `srt_configs_hybrid_arch.py` | 95 | hybrid arch config |
| `srt_layers_quantization_mxfp4_marlin_moe.py` | 73 | **relax SM90/SM120 gate → SM80** |
| `srt_configs_kimi_k3.py` | 34 | config defaults |
| `kernels_ops_attention_kda_fused_decode.py` | 13 | fused KDA decode kernel |

Plus the ops discipline that kept it production-safe:

- **Watchdog + autorestart**: crash → auto-restart → auto-bench smoke, all logged
- **Promote gates**: a change reaches production only after a same-protocol A/B win + watchdog green
- **Evidence tiers**: every number in this README traces to a raw `bench-result.txt` / `.jsonl` retained on the cluster

## 4 · The data

### Production throughput — 24 GPUs (primary)

vLLM `benchmark_serving` against the live service, Dec 24; prompts ≈1,112 in / 256 out; raw JSON retained per level.

| Concurrency | Output tok/s | Total tok/s (in+out) | Median TTFT |
|---:|---:|---:|---:|
| 1 | 35.7 | 190.5 | 1.51 s |
| 4 | 77.6 | 414.6 | 1.56 s |
| 8 | 98.2 | 532.5 | 1.63 s |
| **16 (peak)** | **118.4** | **632.9** | 2.76 s |
| 20 (steady) | 115.2 | 615.6 | 2.70 s |

![Throughput vs concurrency](assets/throughput-concurrency.svg)

### Latency & long context

![Latency and long-context](assets/latency-context.svg)

- **384K needle test PASS** — exact retrieval of a sentinel at 300,629 tokens (cold 148.5 s / warm 4.8 s)
- TTFT @ 64K cold prompt: **22.3 s**; @ 262K with 131K uncached: **62.9 s** (prefix cache skips half the prefill; measured Dec 23 on the same 24-GPU PP3 config running the earlier DSpark n=11 draft — since switched to DFlash2 n=4)
- Quality: **MMLU 5-shot 90.70%±1.20** (lm-eval harness); **AIME 2025 96.7%** — sample-averaged scoring (25×2), per-question 0/1 detail not retained; treat as directional

### Tuning campaign record (16-GPU config, historical)

The A/B discipline that selected every production knob — same-protocol wins only, candidates that lost were reverted. Raw logs for each step are retained on the cluster; full narrative in [`docs/tuning-log.md`](docs/tuning-log.md).

| Step | Change | Result (16-way, output tok/s) | Verdict |
|---|---|---:|---|
| baseline-original | socket pinning + 16-way | 205.35 | kept |
| exp3 | max-num-batched-tokens 3072→6144, KV pool 24→20 GiB/GPU | 244.23 | **kept** |
| exp5 | prefix retention 9216 | 254.73 | **kept** |
| iter5 | CUDA graph capture sizes [1..16] | 267.80 | **kept** |
| iter7 | DBO `pp-p2p-overlap` | — | **kept** (step-time gate −10%) |
| draft d8/d6 | draft NUM_TOKENS 11→8/6 | 251.20 / 249.06 | reverted |
| accept-weight 0.60 | speculative accept weight | 242.51 | reverted |
| MBT 8192 | max-num-batched-tokens | 229.81 | reverted (6144 is the sweet spot) |

## 5 · Validate it yourself

Everything needed to reproduce the numbers is in the repo:

- **Bench protocol**: [`docs/bench-protocol.md`](docs/bench-protocol.md) — fixed prompts, fixed sampling, same-round A/B rules
- **Driver scripts**: [`scripts/bench/`](scripts/bench/) — 13 benchmark/promote scripts including the port-race and orphan-container handling
- **Tuning log**: [`docs/tuning-log.md`](docs/tuning-log.md) — every step above, including the negative results
- **SM80 findings**: [`docs/findings-sm80.md`](docs/findings-sm80.md) and [`docs/sm80-blockers.md`](docs/sm80-blockers.md) — what breaks on Ampere and why

If you're serving Kimi-K3-class models on A800/SM80 and hit any of the gaps in §2, please open an issue — patches were validated on one cluster; independent reproduction is exactly what we'd like to see. The engine-side fp8-KV-for-MLA discussion continues in [vllm-project/vllm#59016](https://github.com/vllm-project/vllm/issues/59016).

## Acknowledgements

Standing on the shoulders of:

- **[darkmaniac7](https://huggingface.co/darkmaniac7)** — author of the **k31q v2** quantized weights (~691 GB hybrid-precision checkpoint) that this deployment serves. The quantization quality is theirs; this repo only engineers the serving around it.
- **fiore-lab** — EXL3 conversion work and the compatibility analysis behind the k31q ecosystem; their published top-1 agreement methodology (98.46% vs reference) anchored how we framed quality comparisons.
- **[Moonshot AI](https://moonshotai.github.io/Kimi-K3/thoughts.html)** — for open-sourcing Kimi K3's weights and technical report, and for the KVV verification toolkit.
- **SGLang & vLLM communities** — the foundation this patch set modifies; lm-eval-harness and inspect-ai for the evaluation tooling.

Weights used: community k31q v2 build (darkmaniac7), EXL3 3-bit conversions (fiore-lab), original weights (Moonshot AI). Please review and comply with their respective model licenses.

## License

MIT — see [LICENSE](LICENSE). Patches modify upstream SGLang; upstream licenses apply to their code.
