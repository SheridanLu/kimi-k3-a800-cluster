# marlin-sm80 — MXFP4 Marlin gates relaxed to SM80

Two independent capability gates refuse to run Marlin MXFP4 below SM90:

1. `mxfp4.py` (the non-grouped MoE loader path)
2. `mxfp4_marlin_moe.py` (the grouped MoE runner path)

Marlin is a W4A16 GEMM: 4-bit weights, bf16/fp16 tensor-core arithmetic,
e2m1 unpacking done with integer shifts. It was originally written **for**
Ampere and has no architectural dependency past SM80. The SM90+ check is a
dispatch that names architectures instead of asking about capabilities — the
same pattern documented in [dsv4-on-ampere](https://github.com/Hakureirm/dsv4-on-ampere)'s
ten-blockers write-up ("a capability check standing in for a capability").

| file | content |
|---|---|
| `0001-mxfp4-sm80-gate.v0.5.23.diff` | second gate (`MXFP4 Marlin requires SM90+.`) admits SM80 |
| `0002-mxfp4_marlin_moe-sm80-gate.v0.5.23.diff` | first gate (`MXFP4 Marlin requires SM90 or SM120.`) admits SM80 |
| `0003`/`0004` `*.v0.5.18.patch` | the 0.5.18 originals; 0003 is adopted as-is from community PR sgl-project/sglang#33589 (8×A800-proven), 0002 follows the same reasoning for the second gate |

Without this patch the fallback on SM80 is the stock Triton MoE path, which
dequantizes MXFP4 to BF16: ~5.6 TB of weights for the full K3.1-Pro at
TP=8/EP=8 across three nodes. With it, Marlin W4A16 loads ~65 GB per GPU and
the model fits with room for KV cache.

One JIT prerequisite: the Marlin repack kernel is JIT-compiled and its source
requires C++20 `<concepts>`, i.e. **gcc ≥ 10** as the host compiler. See
`scripts/env_setup/gcc10_for_marlin_jit.sh`.
