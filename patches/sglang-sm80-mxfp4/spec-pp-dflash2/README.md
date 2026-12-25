# spec-pp-dflash2 — DFlash2 speculative decoding over pipeline parallelism

The largest work item. Goal: run Kimi's DFlash2 draft model (a 5-layer
sliding-window MLA head) **on the last PP stage**, with target hidden states
piggy-backed upstream on the PP proxy-tensor channel and accept results
looped back — while CUDA graphs stay enabled on every stage.

Upstream SGLang has a spec-PP design (PR #36261) and a DFlash draft family,
but the 0.5.23 tree this project pinned predates/cross-cuts both, so the glue
was re-derived against the main-branch design and then debugged through ~25
ignition rounds (r26-r50). One-line summary of every failure class:

| file | content |
|---|---|
| `0001-dflash_worker_v2.py.diff` | the spec-PP worker: draft registration, verify entry points (`_pp_forward_batch_generation/_verify`), accept/commit loop, `target_predict` semantics alignment, PP routing in `forward_batch_generation` (r30: the non-overlap scheduler path passes `pp_proxy_tensors=` but the function signature had no such parameter and its PP internals were dead code), r34 cross-stream race fix (`torch.cuda.synchronize()` before accept reads shared logits), r33/r47b/r49/r50 diagnostic probes |
| `0002-dflash_utils.py.diff` | `DFlashDraftConfig` missing fields (`selector_rank` + 3 others) and parse wiring |
| `0003-models-dflash.py.diff` | `DFlash2DraftModel` + `CandidateSelector` registration (`EntryClass`), draft forward path |
| `0004-dflash_mla_ctx.py.current` | net-new: MLA draft context helpers |
| `0005-kimi_k3_dflash.py.current` | net-new shim: `dflash_aux_` PP proxy-tensor key prefix |
| `0006-kernels-ops-speculative-dflash.py.diff` | backported triton kernels: `_selector_walk_kernel` / `selector_walk_triton` + `_is_pow2_above_one`, and fix41 — `dflash_grouped_conv()` was backported **truncated** (early-return on `num_tokens==0`, then the kernel-launch block and final `return out` missing entirely), so every real call fell through and returned `None`; verified offline vs fp32 reference (rel ≈ 2e-3, bf16 eps 7.8e-3) |
| `0007-kda_backend-request-scoped-scratch.diff` | r32/r43: KDA verify snapshots must be keyed by **request row space** (`req_pool_indices`), not batch position — with spec-PP the commit is deferred several PP iterations and other microbatches verify in between; capture-time buffers must be static per-bs tensors refreshed in-place by `_replay_metadata`, or every replay snapshots into capture-dummy rows and the deferred commit reads zeros (poisoned recurrent state, `snap_norm=0`) |
| `0008-hybrid_linear_attn_backend-replay-refresh.diff` | the hybrid-backend half of the same contract: static `pp_verify_intermediate_list` allocation + in-place refresh from live `req_pool_indices` before each replay; `pp_commit_mamba_after_verify` gains an explicit `state_indices_tensor` so a deferred PP commit doesn't read the *current* microbatch's forward metadata |
| `0009-decode_cuda_graph_runner-ppproxy-rawnumtoken.diff` | r46/r47b/r49/r50: verify graphs re-enter replay under PP>1 (single-staging contract), plus the **final fix** — the `PPProxyTensors` output slice `v[:self.bs]` → `v[:self.raw_num_token]`. Verify batches carry 5 token rows per request; slicing by `bs` shipped 1 row and zeroed the rest, so the receiving stage kept capture-dummy rows and every token lost its residual context (word-soup under CUDA graph, clean under eager, which doesn't slice) |
| `0010-runner_utils-buffers-dflash-aux-bank.diff` | r29: allocate `dflash_aux_*` slots in the decode-graph buffer banks (KeyError otherwise), and widen the `hidden_states` proxy bank from `max_bs` rows to `max_num_token` rows (the verify capture consumes token-width rows while out_cache_loc is sliced to `bs * draft_width`) |
| `0011-runner-base_runner.diff` | the FB-shared buffer half of the same allocation |

Diagnostic probes (`SGLANG_DFLASH_PROBE=1`, off by default): r33 accept
tracing, r47b capture/replay logits-buffer fingerprinting, r49 buftrace
three-phase buffer reconciliation, r50 stage-stash. The final bug was located
by r50's `stage=in` probe showing the aux tensor sum `[5.02, 0, 0, 0, 0]` —
row 0 real, rows 1-4 capture-dummy zeros — pointing straight at the send-side
slice.
