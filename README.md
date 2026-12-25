<div align="center">

# Serving Kimi K3.1 (2.8T MoE) on 16× A800 — k31q + DSpark + Pipeline Parallelism

**[English](./README.md) | [简体中文](./README.zh-CN.md)**

![GPU](https://img.shields.io/badge/GPU-16%C3%97A800--80G-2f6fdb) ![Context](https://img.shields.io/badge/context-393K_tokens-0f9d58) ![Throughput](https://img.shields.io/badge/aggregate-509%E2%80%93515_tok%2Fs_(c20)-e8710a) ![License](https://img.shields.io/badge/license-MIT-blue)

A production recipe, patch set and benchmark discipline for serving **Moonshot AI's Kimi K3.1** on A800 (SM80) nodes that the official MXFP4 deployment path cannot support — including speculative decoding over pipeline parallelism, which upstream explicitly does not support yet.

</div>

---

## TL;DR

| Metric | Before | After | Δ |
|---|---:|---:|---|
| Single-stream decode (tok/s) | 9.4 | **58.6** | **6.3×** |
| Median TTFT, 16-way (ms) | 11,220 | **930** | **12.1×** |
| Aggregate, 20-way steady (tok/s) | 360 | **509–515** | **+40%** |
| Aggregate, 16-way chain (tok/s) | 205.4 | **267.8** | **+30%** |
| Long context | — | **393K** | needle-verified @ 384K |
| Quality kept | — | **AIME 96.7% · MMLU 90.70%** | no regression through the whole campaign |

![Headline speedups](assets/headline-speedups.svg)

![Cluster topology](assets/architecture.svg)

## Results

### Every step measured, every gain kept

Two benchmark protocols, both with raw logs retained. Gains were promoted only after a same-round A/B beat the incumbent; failed candidates were reverted and are listed too.

![Tuning chain](assets/tuning-chain.svg)

**Protocol A** (vLLM `benchmark_serving`, 16-way, 64 prompts × 512-in/256-out): `205.35 → 244.23 → 254.73 → 267.80 tok/s`
**Protocol B** (20-way steady-state, ABBA-controlled): `360 → 509–515 tok/s`, with the A-leg re-run (351) confirming the gain is real, not time drift.

### What the tuning steps actually were

| Step | Change | Result (Protocol A) | Verdict |
|---|---|---:|---|
| baseline-original | socket pinning + 16-way | 205.35 | kept |
| exp3 | max-num-batched-tokens 3072→6144, KV pool 24→20 GiB/GPU | 244.23 | **kept** (TTFT 11,220→930 ms) |
| exp5 | prefix retention 9216 | 254.73 | **kept** |
| iter5 | CUDA graph capture sizes [1..16] | 267.80 | **kept** |
| iter7 | DBO `pp-p2p-overlap` | — | **kept** (step-time gate −10%) |
| draft d8/d6 | draft NUM_TOKENS 11→8/6 | 251.20 / 249.06 | reverted |
| accept-weight 0.60 | speculative accept weight | 242.51 | reverted |
| MBT 8192 | max-num-batched-tokens | 229.81 | reverted (6144 is the sweet spot) |

### Latency & long context

![Latency and long-context](assets/latency-context.svg)

- **384K needle test PASS** — exact retrieval of a sentinel at 300,629 tokens (cold 148.5 s / warm 4.8 s)
- TTFT @ 64K cold prompt: **22.3 s**; @ 262K with 131K uncached: **62.9 s** (prefix cache skips half the prefill)
- Quality across the whole campaign: **AIME 2025 96.7% (29/30)**, **MMLU 5-shot 90.70%±1.20** (lm-eval harness)

## Why this is non-trivial

The official MXFP4 checkpoint is ~1.56 TB — it does not fit 16× A800 (1.28 TB VRAM) once KV cache is considered, and its kernels are gated to Hopper/Blackwell. Our path:

| | Official MXFP4 path | This repo (k31q v2) |
|---|---|---|
| Weights on disk | ~1,561 GB | **~691 GB** |
| Fits 16× A800-80G | ✗ | **✓** (KV pool 20 GiB/GPU + 160 GiB CPU offload) |
| SM80 kernels | ✗ (gated SM90/SM120) | **✓** backported marlin MoE + MLA attention |
| Speculative decoding | ✗ over PP (unsupported ≤0.15) | **✓** DSpark-style draft on the PP last stage |
| Max context | — | **393,216 tokens** |

### What we changed vs upstream (SGLang 0.5.23)

12 patches, all in [`patches/`](patches/), applied against the PyPI wheel:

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

Plus ops glue that mattered as much as the kernels: a service watchdog, port-release race fixes, orphan-container cleanup, ready-check that actually checks readiness.

## Ops discipline

- **Watchdog + autorestart**: crash → auto-restart → auto-bench smoke, all logged
- **Promote gates**: a change reaches production only after a same-protocol A/B win + watchdog green
- **Evidence tiers**: every number in this README traces to a raw `bench-result.txt` / `.jsonl` retained on the cluster

## Repository layout

```
├── patches/sglang-k31q-pp/     # the 12 patches above (serving path)
├── patches/sglang-sm80-mxfp4/  # earlier SM80 MXFP4 campaign (backports, attention, spec-decode)
├── scripts/bench/              # 13 benchmark/promote driver scripts (A/B discipline)
├── docs/                       # tuning log, bench protocol, SM80 findings & blockers
└── assets/                     # charts (SVG, bilingual)
```

## Acknowledgements

Standing on the shoulders of:

- **[darkmaniac7](https://huggingface.co/darkmaniac7)** — author of the **k31q v2** quantized weights (~691 GB hybrid-precision checkpoint) that this deployment serves. The quantization quality is theirs; this repo only engineers the serving around it.
- **fiore-lab** — EXL3 conversion work and the compatibility analysis behind the k31q ecosystem; their published top-1 agreement methodology (98.46% vs reference) anchored how we framed quality comparisons.
- **[Moonshot AI](https://moonshotai.github.io/Kimi-K3/thoughts.html)** — for open-sourcing Kimi K3's weights and technical report, and for the KVV verification toolkit.
- **SGLang & vLLM communities** — the foundation this patch set modifies; lm-eval-harness and inspect-ai for the evaluation tooling.

Weights used: community k31q v2 build (darkmaniac7), EXL3 3-bit conversions (fiore-lab), original weights (Moonshot AI). Please review and comply with their respective model licenses.

## License

MIT — see [LICENSE](LICENSE). Patches modify upstream SGLang; upstream licenses apply to their code.

</div>
