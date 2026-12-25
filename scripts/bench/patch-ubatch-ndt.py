#!/usr/bin/env python3
"""Patch ubatch_utils.py: slice num_draft_tokens_per_req per microbatch.

Root cause of the (8,) vs (16,) broadcast crash in mamba_hybrid.prepare_attn:
_slice_input_batch slices every per-request field with [req_start:req_stop]
but carries num_draft_tokens_per_req over unchanged (full-batch length).
K3.1's mamba_hybrid state reads it during the forward pass to build the GDN
spec-row sentinel, so the sub-batch must expose its own requests' rows.
"""
import sys

P = sys.argv[1] if len(sys.argv) > 1 else \
    "/mnt/nvme/k31-iter-20261217/overlap-phase0/vllm/v1/worker/gpu/ubatch_utils.py"
s = open(P).read()
if "num_draft_tokens_per_req=(" in s:
    print("ALREADY_PATCHED")
    sys.exit(0)

helper = '''def _slice_num_draft_tokens(src, req_start, req_stop, num_reqs_padded):
    """Per-request draft counts sliced to one microbatch.

    The sub-batch carries the full-batch array unchanged by default (draft
    fields belong to the merged sampling pass), but K3.1 mamba_hybrid reads
    it during the forward pass to build the GDN spec-row sentinel, so the
    sub-batch must expose its own requests rows. Rows past the source array
    (CUDA-graph padding) are 0; is_decode is False for them anyway.
    """
    ndt = np.full(num_reqs_padded, 0, dtype=np.int32)
    n = min(len(src) - req_start, num_reqs_padded)
    if n > 0:
        ndt[:n] = src[req_start : req_start + n]
    return ndt


def _slice_input_batch('''
s = s.replace("def _slice_input_batch(", helper, 1)

old = """        is_prefilling_np=input_batch.is_prefilling_np[req_start:req_stop],
        prefill_runs_as_decode_np="""
new = """        is_prefilling_np=input_batch.is_prefilling_np[req_start:req_stop],
        num_draft_tokens_per_req=(
            None
            if input_batch.num_draft_tokens_per_req is None
            else _slice_num_draft_tokens(
                input_batch.num_draft_tokens_per_req, req_start, req_stop, num_reqs_padded
            )
        ),
        prefill_runs_as_decode_np="""
assert old in s, "anchor not found"
s = s.replace(old, new, 1)
open(P, "w").write(s)
print("PATCHED")
