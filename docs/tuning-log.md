# Tuning Log — 2026-12-10 → 2026-12-23

One production configuration, reached through ~20 single-variable experiments. Every promoted
change had to beat the incumbent on a same-round benchmark; failures were kept and are listed too.

## Phase 0 — fp8 KV + DSpark preparation (12-10)

Pre-registered review confirmed FP8 KV (`fp8_ds_mla`) + DSpark draft compatibility. Single change:
KV dtype `bfloat16 → fp8_ds_mla`, draft stays BF16. KV capacity went from 1.39M to 2.12M tokens
(3.5× concurrency headroom). Watchdog (auto-restart) service added the same day.

## Phase 1 — RoCE rank-pinned HCA (12-11)

NCCL/RoCE was falling back to the bond interface. Fix: per-rank exact HCA pinning
(node0 → `mlx5_bond_0:1`, node1 → `bond_1:1`). Static checks all pass; cross-node bandwidth
measured 2866–3520 MB/s ≈ 3.3–4.1× the bond interface.

## Phase 2 — first frozen production (12-12/12-13)

FP8 + DSpark, MAX_SEQS=8, MBT=3072, MAX_LEN=393216. Measured c1/c4/c8 aggregate:
**9.37 / 12.18 / 22.93 tok/s** (raw `shortbase-c1248.jsonl`). 12/12 read-only quality gate passed.

Findings from read-only study in this window:
- long prefills starve decodes (7–27 tok/s interference) → later `--prefill-chunk-with-decodes`
- PART 47,46 layer rebalance: theoretical gain only 0–4% — not pursued
- DCP would require porting an upstream PR; SM80 Triton MLA sparse path doesn't support it — dropped

## Phase 3 — the single-variable chain (12-16 → 12-17)

Protocol: vLLM-style benchmark, 64 prompts, input 512 / output 256, concurrency 16.

| Exp | Change | Aggregate tok/s | Verdict |
|---|---|---|---|
| baseline-original | socket netdev pinning + 16 concurrent | **205.35** | keep |
| exp3 | + max-num-batched-tokens 6144 (KV pool 24→20 GiB to avoid OOM) | **244.23** | promote; TTFT median 11,219.91 → 930.19 ms (12×) |
| exp4 | MBT 8192 instead | 229.81 | reject — 6144 is the sweet spot |
| exp5b | + prefix-cache retention 9216 (guard raised 3072→8192; must be a multiple of tokens_per_chunk for fp8) | **254.73** | promote |
| iter5 | + CUDA graph capture sizes [1..16] (was capturing only large batch sizes) | **267.80** | promote |
| — | draft width 11→8 / →6 | 251.20 / 249.06 | reject |
| — | accept_weight 0.12→0.60 | 242.51 | reject |
| — | all-reduce 2-stage | 266.28 | reject (did not clear bar) |

### The four failures behind one promotion (retention experiment)

Promoting exp5b required a node restart; four separate infra faults surfaced and were fixed before
the number could be trusted: health-check false-ready (port up before weights loaded), orphan
containers surviving "stop", a race on port 8100, and a ghost listener from an old process.
All four are encoded as guards in the bench/promotion scripts in `scripts/bench/`.

## Phase 4 — DBO overlap (12-18)

`--enable-dbo --dbo-schedule pp-p2p-overlap` with a pre-registered gate (step time −10%).
Passed and promoted. Cross-node pipeline sync wait was ~32% before; SendRecv accounted for
45–49% of per-layer time (PP1 period 15.66 ms across 93 layers), which is why overlap mattered.

## Phase 5 — 20-way steady state & adaptive-K (12-21 → 12-23)

Production steady-bench, 20 concurrent, high prefix-cache hit rate. ABBA alternation:

```
A1 (pre)  = 360.27 / 361.38 tok/s
B  (post) = 508.79 / 515.09 tok/s   (+40%)
A2 (back) = 351 tok/s               → gain is real, not drift
```

Adaptive-K speculative tiers: production uses tiers=[1,2,3], confidence=[0.60,1.15].
Single-stream: 37.8 → 58.6 tok/s with the overlap+draft stack.
Long-context TTFT (raw `night23/bench.jsonl`): 64K cold = 22.28 s; 262K (131K uncached) = 62.88 s.

## Diagnostics worth keeping

- **Speed collapse root cause**: with 6 long-context running requests, KV水位 67.5%→88.7% in one
  minute triggers CPU KV offload; PCIe measured ~18 GB/s while a single 384K-context request's KV
  is tens of GiB — the bidirectional shuffle blocks decode steps synchronously, a positive
  feedback loop. `stage_timing` showed 96% of the time in forward (not network).
- **Speculative-decode failure mode**: acceptance collapsing 4.88 → 1.12 drove a single stream to
  0.9 tok/s — monitor accept length, not just throughput.
- 384K needle test: 300,629-token context, exact retrieval, cold 148.5 s / warm 4.8 s.
