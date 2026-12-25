# Benchmark Protocols & Evidence Tiers

Two protocols are used in this repo. They are **not interchangeable** — never compare a number
from one against the other.

## Protocol A — same-protocol chain benchmark (tuning decisions)

- vLLM `benchmark_serving`-style driver: `scripts/bench/bench-baseline-clean.sh`
- 64 prompts, input ≈512 tokens, output 256 tokens, concurrency 16, single round per config
- Metrics read from the driver's standard output: output throughput (tok/s aggregate),
  Mean/Median/P99 TTFT (ms)
- Used for: the 205.35 → 244.23 → 254.73 → 267.80 chain and every accept/reject decision
- Raw evidence: full `bench-result.txt` per step (kept server-side per experiment dir)
- TTFT anchor numbers (median): 11,219.91 ms (baseline-original) → 930.19 ms (exp3)

## Protocol B — production steady-state bench (c20)

- Self-developed steady driver (`k31-test-proxy.py` family), 20 concurrent, mixed natural
  prompts ≈8K, sustained window, prefix cache warm (high hit rate ~94%)
- Metrics: `aggregate_tok_s`, `per_req_mean_tok_s`, `ttft_mean_s`, per-request JSONL
- Used for: 360 → 509–515 (+40%), single-stream 37.8 → 58.6, long-context TTFT rows
- Raw evidence: per-request JSONL lines, e.g.
  `{"c": 8, "aggregate_tok_s": 22.929, "ttft_mean_s": 17.688, "errors": 0}` (first deployment baseline)
  `{"aggregate_tok_s": 508.79}` / `{"aggregate_tok_s": 515.09}` (post-tuning, repeated across
  independent runs: 514.88 / 510.17 / 506.25)
- ABBA discipline for A/B claims: measure A1 → B → A2 (back to A config). A claim is accepted only
  if A1≈A2 and the B delta exceeds round-to-round variance. Record: A1=360.27/361.38, B=508.79/515.09,
  A2=351.

## First-deployment baseline (the "before" column)

- Raw JSONL, 2026-12-13 (label `shortbase-c1248`), per-concurrency prompt/output sizes:
  - c1: 126-in/256-out → **9.366 tok/s** aggregate (decode 9.367), TTFT 0.412 s
  - c4: 514-in/1024-out → 12.178 tok/s
  - c8: 1021-in/2048-out → **22.929 tok/s**, TTFT 17.688 s

## Long-context latency

- 64K prompt, cold (cache=0): TTFT 22.280 s
- 262K prompt, 131K uncached: TTFT 62.876 s
- 384K needle: 300,629-token context, exact token-sequence retrieval, cold 148.5 s (~2.0K tok/s
  prefill+decode), warm 4.8 s
- Note: another 64K measurement exists with mean TTFT 46.2 s under a different protocol
  (3-way concurrent random text) — do not mix with the 22.28 s number.

## Quality evaluation

- AIME 2025: KVV + inspect-ai, 30 samples, 1 epoch, thinking effort max, max_tokens 98304 →
  **96.7% (29/30)**; per-sample traces and the single error (extraction 119 vs target 117) retained
- MMLU: official `lm-eval`, 5-shot → **90.70% ±1.20** (full log retained; humanities 90.0 /
  other 87.7 / social 93.3 / stem 91.6)

## Rules we held

1. One variable per experiment; the incumbent config is re-runnable at any time.
2. Promotion requires a same-round win plus a maintenance window with automatic rollback.
3. A "no change / zero" claim must state its search scope.
4. Keep negative results (they are in `docs/tuning-log.md`).
