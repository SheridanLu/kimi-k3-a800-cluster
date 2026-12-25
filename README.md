# Serving Kimi K3 (2.8T MoE) on 16× A800-80G

**k31q quantization · TP8×PP2 pipeline serving · speculative decoding · a measured tuning campaign**

This repo documents how we put a 2.8T-parameter Mixture-of-Experts model (93 layers, 896 experts)
into production on a 2-node, 16× NVIDIA A800-80G (Ampere, SM80) cluster — hardware that the
official weights and kernels do not support — and how we tuned it from first deployment to the
final configuration, with every headline number backed by raw benchmark output.

```
┌───────────────────────── node 1 ─────────────────────────┐   ┌───────────────────────── node 2 ─────────────────────────┐
│  stage 0: layers 0–45 (embedding + vision tower)          │   │  stage 1: layers 46–92 + LM head + draft model            │
│  TP=8  (8× A800-80G, NVLink)                              │◄──┼── TP=8  (8× A800-80G, NVLink)                             │
│  KV pool 20 GiB/GPU, fp8_ds_mla                           │P2P│  KV offload 160 GiB (CPU)                                 │
└───────────────────────────────────────────────────────────┘   └───────────────────────────────────────────────────────────┘
        RoCE v2 / 25GbE between nodes (rank-pinned HCA)  ·  OpenAI-compatible API on node 2 :8100
```

## Results (all numbers from raw logs, see [docs/bench-protocol.md](docs/bench-protocol.md))

| Metric | First working deployment | Final configuration | Gain |
|---|---|---|---|
| Single-stream decode | 9.4 tok/s | **58.6 tok/s** | **6.3×** |
| — of which DSpark speculative decoding | 37.8 → | 58.6 tok/s | +55% |
| Same-protocol 16-way benchmark (64 prompts, 512-in/256-out) | 205.4 tok/s | **267.8 tok/s** | **+30%** |
| 20-way steady-state aggregate (ABBA-controlled) | 360 tok/s | **509–515 tok/s** | **+40%** |
| Median TTFT (16-way benchmark) | 11,220 ms | **930 ms** | **12.1×** |
| Long-context TTFT | — | 64K: 22.3 s · 262K: 62.9 s | — |
| Context length (verified) | untested | 393,216 tokens — 384K needle test passed (300K-token exact retrieval) | — |
| Quality (no regression through the whole campaign) | — | AIME 2025: 96.7% (29/30) · MMLU 5-shot: 90.70% ±1.20 | — |

Tuning chain, same protocol, one variable at a time (raw `bench-result.txt` for every step):

| Step | Change | Aggregate tok/s |
|---|---|---|
| baseline | 8 concurrent, max-num-batched-tokens 3072 | 22.9 |
| +socket netdev pinning, 16 concurrent | | 205.4 |
| +MBT 6144 (KV pool 24→20 GiB to fit) | | 244.2 |
| +prefix-cache retention 9216 | | 254.7 |
| +CUDA graph capture sizes [1..16] | | 267.8 |
| +DBO `pp-p2p-overlap` | (promoted to production) | — |
| 20-way steady-state (production, high prefix-cache hit) | | 509–515 |

Negative results we kept: MBT 8192 → 229.8 (6144 is the sweet spot); narrower draft widths (d8/d6) → 251/249;
`accept_weight` 0.60 → 242.5; all-reduce 2-stage → 266.3 (did not clear the bar).

## Why this is non-trivial

1. **Official weights physically do not fit.** The official MXFP4 checkpoint is ~1.56 TB
   (> 16×80 GB = 1.28 TB total VRAM *before* KV cache), and the MXFP4 marlin kernels are gated to
   Hopper/Blackwell — A800 is SM80. We use a community **k31q v2 hybrid quantization** (~691 GB:
   experts at ~2.04 bpw vector quantization + dense/attention/shared-expert/LM-head at 6-bit EXL3,
   vision & embeddings high-precision) and backport the SM80 kernel paths ourselves.
2. **Pipeline parallelism × speculative decoding is unsupported upstream.** vLLM ≤0.15 documents PP
   as incompatible with speculative decoding; DSpark-with-PP fails explicitly on some models
   (see vllm#63158). The patches here make a DFlash2/DSpark-style draft model run on the last
   pipeline stage, including replay/refresh fixes for the hybrid linear-attention backend and
   CUDA-graph runner fixes for PP draft banks.
3. **Twelve SGLang patches** (0.5.23 base) cover: hybrid KDA+MLA memory pool, model wiring for
   24 gated-MLA + 69 KDA-linear-attention layers, MLA attention geometry fixes on SM80
   (incl. the `Lk==160` decode branch), MXFP4 marlin gate relaxation to SM80, and multimodal
   processor registration. See [`patches/`](patches/).
4. **Ops discipline**: scripted maintenance windows with automatic rollback on failure, ABBA
   alternation to rule out time drift, and every promoted number backed by a same-round raw log.

## Repository layout

```
patches/
  sglang-k31q-pp/        12 patches vs SGLang 0.5.23: k31q model wiring, KV pool, SM80 MLA kernels, MXFP4 gate, PP serving
  sglang-sm80-mxfp4/     earlier SM80 campaign: official MXFP4 via marlin gate relaxation + DFlash2 speculative + PP (3-node PP3)
scripts/bench/           benchmark drivers, single-variable experiment scripts, promotion scripts, spec-acceptance sampler
docs/
  tuning-log.md          the full iteration story 2026-12-10 → 12-23, including the four failures behind one promotion
  bench-protocol.md      exact benchmark protocols and evidence tiers for every number above
  sm80-blockers.md       hardware/software blockers hit on SM80 and their resolutions
```

## Reproducing

1. **Hardware**: 2 nodes × 8 A800-80G (NVLink within node, ≥25GbE RoCE between nodes).
   A single node with ≥8×80G works with PP=1 once weights fit.
2. **Weights**: community k31q v2 hybrid-quantized checkpoint (97 safetensors shards + codebooks +
   DSpark draft head), verify SHA256 per shard. (Any k31q-format checkpoint of the same model works.)
3. **Runtime**: SGLang 0.5.23 wheel; apply `patches/sglang-k31q-pp/*.patch`; SM80 needs the
   marlin/attention patches included there.
4. **Serve** (key parameters): `--tp 8 --pp 2 --pipeline-parallel-size 2`, `--max-model-len 393216`,
   `--max-num-seqs 20`, `--max-num-batched-tokens 6144`, KV `fp8_ds_mla`,
   `--speculative-config` with the DSpark draft (num_speculative_tokens=11), CUDA graph sizes 1–20.
5. **Benchmark**: `scripts/bench/bench-baseline-clean.sh` (vLLM `benchmark_serving`-style, 64 prompts,
   512-in/256-out, concurrency sweep) — compare against the chain in the table above.

`node1.example` / `node2.example` / `node3.example` in scripts are placeholders for your hosts;
`sk-REDACTED` marks where an API key goes.

## Notes on evidence quality

- 205→268 chain and TTFT 11,220→930 ms: raw vLLM-style benchmark output, same protocol, retained per step.
- 9.4 tok/s: raw per-request JSONL (c=1, 126-in/256-out, 2026-12-13). 58.6: raw JSONL (2026-12-21/23).
- 360→509–515: raw JSONL, ABBA alternation (A1=360, B=509/515, A2=351) to exclude drift.
- Quality evals: AIME 2025 via KVV + inspect-ai (30 samples, per-sample traces retained);
  MMLU via official `lm-eval` (5-shot, ≈570-sample run, log retained).

## Acknowledgements

- [vLLM](https://github.com/vllm-project/vllm) / [SGLang](https://github.com/sgl-project/sglang) — serving runtimes
- The k31q / EXL3 / DSpark community quantization efforts (darkmaniac7's k31q v2 build, fiore-lab's
  EXL3 conversions) — this repo contributes the *serving side*, not the quantization itself
- Moonshot AI for KVV and open model releases

## License

MIT for everything authored here; patches carry the terms of their upstream projects.
