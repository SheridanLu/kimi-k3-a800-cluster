# Blockers: every wall between stock SGLang 0.5.23 and Kimi-K3.1-Pro on 24×A800

Fifty ignition rounds (r1-r50) between the first full-model attempt and the
final 28.4 tok/s + DFlash2 configuration. This is the complete list of what
actually stopped the server, in rough chronological order, with the root
cause and the fix for each. The moral, same as every Ampere port before it:
most of these are not hardware limits — they are dispatch code that named
architectures instead of asking about capabilities, and PP/spec code that
assumed a single-process world.

Related reading: [dsv4-on-ampere's ten-blockers](https://github.com/Hakureirm/dsv4-on-ampere/blob/main/docs/ten-blockers.md)
(DeepSeek-V4 on SM80, same failure taxonomy).

## Phase 0 — pre-flight gates (found by static analysis, fixed before first launch)

### B1. MXFP4 Marlin capability gate (two of them)
`mxfp4.py` and `mxfp4_marlin_moe.py` both raise `MXFP4 Marlin requires SM90+`.
Without Marlin, the fallback Triton MoE path dequantizes to BF16: ~5.6 TB of
weights, physically impossible. Marlin itself is W4A16 and was born on
Ampere. Fix: admit SM80 in both gates (community PR #33589 + same-shape fix
for the second gate). → `patches/marlin-sm80/`

### B2. decode attention Lk=608 has no branch
`kv_lora_rank=576 + rope=32 → Lk=608`. The dispatch's `next_power_of_2`
fallback happens to pick 1024 — but the 192 KB shared-memory footprint at
default `BLOCK_N=32, num_stages=2` exceeds the A800's ~163 KB limit. Fix:
explicit `Lk==608` branch + `BLOCK_N` clamped to 16 on SM80 (~96 KB).
→ `patches/sm80-attention/`

### B3. extend attention same story, worse math
Default Ampere tile `(BLOCK_M, BLOCK_N) = (32, 64)` needs ~192 KB with a
1024-wide model block — a guaranteed crash on the first prefill. Fix: force
`(32, 16)` for `Lq==608`.

### B4. (trap) the 0.4B patch shape does not transfer
The Kimi-K3-0.4B smoke test ran with `Lk=160` (128+32). Its patch shape
`(512, 96)` never compiles (not a power of two); `(512, 128)` compiles and
**silently drops 64 latent dims**. 608 must be 1024+0, with smem pressure
handled on the N axis.

### B5. TP=EP=24 is impossible; PP is mandatory
896 experts are not divisible by 24 GPUs, so `TP=EP=24` is out. The only
clean factorization is PP3×TP8×EP8 (31 layers per node). Weights:
96 shards, 1561 GB.

### B6. KV cache budget
8 DSA layers × (576 latent + 4096 index_k) in fp8 ≈ **37 KB/token**; the
mamba (KDA) layers take their own pool. This drove `--mem-fraction-static 0.94`,
`--max-total-tokens 200000`, and forcing fp8 KV.

## Phase 1 — environment (r1-r24 territory)

### B7. sglang version drift under your feet
The 0.5.18 patch set was ready to apply when a version check showed the
cluster tree had been upgraded to **0.5.23** by someone else. All patches were
regenerated against 0.5.23 from pristine copies pulled off the box. Lesson:
verify the tree fingerprint before `patch --dry-run`, and keep `.orig-*`
backups — they became the diff baselines for this repo.

### B8. pip dependency resolution wrecks the CUDA stack
Fresh installs let sglang's metadata drag `torch` to 2.14.1+cu130 and
`transformers` to 5.19.0 — neither runs with the pinned sglang-kernel.
Fix: pin the whole torch family in one shot to the reference node's exact
versions (torch 2.9.1+cu128, transformers 5.12.1, tokenizers 0.22.2,
compressed-tensors 0.15.0.1, sglang-kernel 0.4.1, flashinfer 0.6.7.post3,
torchcodec 0.9.1, torchao 0.9.0). Never fix piecemeal. → `scripts/env_setup/batch_pin.sh`

### B9. Marlin repack JIT needs gcc ≥ 10
The Marlin weight-repack kernel is JIT-compiled and uses C++20 `<concepts>`.
System gcc is too old → cryptic JIT errors at first load. Fix: install
gcc-10, prepend to PATH, and **clear the failed JIT cache**
(`~/.cache/sglang/jit/sm80/sgl_kernel_jit_gptq_marlin_repack`). → `scripts/env_setup/gcc10_for_marlin_jit.sh`

### B10. deep_gemm import needs nvcc via CUDA_HOME
`CUDA_HOME` must point at the conda env (nvcc installed via
`conda install -n sglang -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8`), and
a libcudart symlink is needed for the JIT stage. → `scripts/env_setup/nvcc_into_conda_env.sh`

### B11. Storage: every PP node needs the full 1561 GB
Multi-node PP still needs complete weights per node. Solution: one node
exports the model over NFS (after `iptables` was found REJECTing tcp/2049 —
the "No route to host" culprit), one node had a full local copy verified
byte-by-byte (96/96 shards match).

### B12. kernels that cannot exist on SM80 — decline them explicitly
`--enable-mamba-cache-stochastic-rounding` requires SM100 PTX; flashinfer KDA
kernels need SM100. Fix: 69 KDA layers run the Triton path; fused decode is
SM80-gated to non-fused. `--enable-hierarchical-cache` conflicts with
`--disable-radix-cache` (which B24 forces).

## Phase 2 — K3.1 backport (config/model class)

### B13. `kimi_k31` model type unknown
0.5.23 registers `kimi_k3` but not the K3.1 variant. Fix: `KimiK31Config`
subclass + registration; DSA top-level keys hoisted from `text_config` via an
alias tuple. → `patches/backport-k31/0002`

### B14. DSA config nesting
The HF config nests `index_topk` / `index_n_heads` / `index_head_dim` /
`index_topk_freq` / `index_skip_topk_offset` one level deeper than the reader
expects. Without aliases the DSA layers silently lose their sparse-attention
parameters. → `patches/backport-k31/0002`

### B15. `kimi_linear_config` isinstance miss
The shipped config's `text_config` does not always deserialize to a real
`KimiLinearConfig` instance, so the `isinstance` check fails. Fix: fall back
to comparing `model_type == "kimi_linear"`. → `patches/backport-k31/0005`

### B16. Draft model builds the wrong KV pool (MHA vs MLA)
`model_config.py` lacked the main-branch `is_dflash_mla_draft` resolution, so
the draft model allocated an **MHA** pool (1536-wide) and the first verify
wrote MLA latents (576-wide) into it. Fix: port the resolution branch; the
draft reports `attention_arch=MLA(576)`. → `patches/backport-k31/0001` (r26)

## Phase 3 — DFlash2 + spec-PP (r26-r50, the long war)

### B17. Draft pieces scattered across the tree
`DFlash2DraftModel` and `CandidateSelector` never registered (`EntryClass`
missing); `DFlashDraftConfig` was missing four fields (`selector_rank` and
friends); `is_flashinfer_available` used but not imported; the
`selector_walk_triton` kernel absent from `kernels/ops/speculative/dflash.py`.
All re-grafted from the PR chain (#36261 design, #49621 DFlash2). → `patches/spec-pp-dflash2/0002,0003,0006`

### B18. Backported kernel truncated mid-function
The backported `dflash_grouped_conv()` ended at the `num_tokens==0` early
return — the triton launch block and final `return out` were missing, so every
real call returned `None` (r40 crash: `'NoneType' object has no attribute
'shape'`). Fix41 restored the launch block (`BLOCK=1024`,
`grid=(tokens, cdiv(H,1024))`, `num_warps=4`) and validated against an fp32
reference: rel err 2e-3 (bf16 eps 7.8e-3). Lesson: a backport that `py_compile`s
and imports cleanly can still be half a function. → `patches/spec-pp-dflash2/0006`

### B19. PP entry point signature mismatch
The non-overlap scheduler's spec-PP branch calls `forward_batch_generation`
with `pp_proxy_tensors=`, but the worker's signature had no such parameter —
and the internal `_pp_forward_*` helpers were fully ported yet **dead code**
with zero call sites. Fix: add the parameter and route at the top of the
function. (r30; the "interface exists but nobody calls it" trap.) → `patches/spec-pp-dflash2/0001`

### B20. Verify accept cross-stream race
Probe evidence: the same tensor read twice in a row disagreed — the accept
path read the shared logits buffer before lm_head's write completed
(row 0 was a prefill-era leftover). Fix: `torch.cuda.synchronize()` at the top
of `_pp_verify_accept` (r34).

### B21. Accept semantics off-by-one (and the misdiagnosis)
r35 shifted `target_predict` rows one position based on a convention reading;
r42's probe proved the opposite alignment (the shift drove accept to 0 and
made the bonus row pick garbage → word soup). Fix: **revert the shift**;
align accept indices to the same-row convention and clamp
`accept_len ≤ block_size − 2`. Lesson: when a probe contradicts your
convention reading, trust the probe. → `patches/spec-pp-dflash2/0001`

### B22. KDA verify scratch keyed by the wrong row space
spec-PP defers the recurrent-state commit by several PP iterations; other
microbatches verify in between, so a scratch row indexed by *this batch's
position* is overwritten before the deferred commit reads it. Fix: key the
snapshot scratch by `req_pool_indices` (request-scoped, pool-sized + 1
discard row) — the same bug upstream fixed in PR #40001 (r32). → `patches/spec-pp-dflash2/0007`

### B23. CUDA-graph replay bakes capture-time rows (the r43-r47 family)
With CUDA graphs on, the captured KDA verify kernels baked per-bs index
buffers; replay never refreshed them, so every replay snapshotted into
capture-dummy rows → deferred commit read never-written zeros (`snap_norm=0`,
accept stuck at 1.00 with word soup; eager was clean). Fix: static per-bs
buffers + in-place `_replay_metadata` refresh from live `req_pool_indices`
before every replay (r43), plus r44: remove `skip_attn_backend_init=True`
from the PP verify call — it marked the verify batch "already planned" while
nobody planned it, so `load_batch` early-exited and all metadata stayed
stale. → `patches/spec-pp-dflash2/0007,0008`

### B24. PP proxy banks: wrong geometry, missing slots
Two bugs in the decode-graph buffer banks: (a) the `hidden_states` proxy bank
was allocated `max_bs` rows but the verify capture consumes `max_num_token`
(= bs × draft width) rows — the KV write then sees `[bs,1,576]` locations
against `[bs*5,1,576]` data (r28 family; receive point also re-aligned with
`residual[:hidden.shape[0]]`); (b) `dflash_aux_*` slots were never allocated
→ KeyError `dflash_aux_7` during capture (r29). Fix: token-width banks +
per-key aux allocation mirroring upstream `allocate_pp_proxy_tensors`. → `patches/spec-pp-dflash2/0010,0011`

### B25. The final one: PP output slice `v[:bs]` (r50)
Decode CUDA-graph runner sliced `PPProxyTensors` outputs by **batch size** —
but verify batches carry 5 token rows per request. Rows 1-4 were dropped, so
the receiving stage's residual context came from capture-dummy zero rows:
every token lost 4/5 of its context. Symptoms: CUDA-graph mode only, accept
length 1.00 with word soup; eager healthy (it doesn't slice). Located by the
r50 stage-stash probe (aux tensor row sums `[5.02, 0, 0, 0, 0]` — row 0 real,
rest zeros, invariant across replays) after r48/r49 ruled out buffer aliasing
and overwrite. Fix: `v[:self.bs]` → `v[:self.raw_num_token]`, matching the
LPO branch. One token. → `patches/spec-pp-dflash2/0009`

### B26. Radix cache + mamba pool crash
The K31 mamba path radix-cache interaction crashes (r13); a None-guard fix
modeled on upstream PR #27324 was prepared but the `--disable-radix-cache`
flag made it moot for this run. Left off.

## What it adds up to

| metric | value |
|---|---|
| model | Kimi-K3.1-Pro, 2.8T MoE, stock MXFP4 checkpoint (96 shards, 1561 GB) |
| topology | 3 nodes × 8 A800-80G, PP3×TP8×EP8, 31 layers/stage, 896 experts EP8 |
| quantization | Marlin W4A16 (MXFP4), ~65 GB/GPU |
| decode | **28.4 tok/s** (512 tokens / 18 s, single stream) vs 28 tok/s no-spec baseline |
| DFlash2 | accept length 2.27-2.50, accept rate 0.32-0.38, CUDA graph on |
| correctness | 512-token coherent Chinese long-form; the four smoke criteria (Marlin active / KDA triton executing / coherent output / throughput) all pass |
| reference points | 0.4B smoke ~700 tok/s (single A800); pre-DFlash2 PP baseline 3.9 tok/s eager → 28 with CUDA graph |

The speedup over the no-spec baseline is modest because the workload is
weight-bandwidth-bound at batch 1; the speculative head's win shows up in
accept length, and the remaining headroom (TBO, larger batches, mem 0.97) is
documented in the README.
