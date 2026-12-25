# sm80-attention — Triton MLA geometry for Lk = Lq = 608

Kimi K3.1's Gated MLA has `kv_lora_rank = 576` + `rope = 32`, so the fused
key length is **608**. 608 cannot be split into pow2 + pow2 (unlike
DeepSeek's 576 = 512 + 64), so the model block must be the full 1024 — and
1024-wide tiles blow past the A800's ~163 KB shared-memory ceiling at the
default block sizes.

| file | content |
|---|---|
| `0001-decode_attention-lk608-sm80.v0.5.23.diff` | decode path: explicit `Lk == 608 → BLOCK_DMODEL=1024, BLOCK_DPE=0` branch (the `next_power_of_2` fallback already lands on 1024, but the explicit branch documents intent and skips the dispatch on other geometries), then `BLOCK_N` clamped to 16 on SM80 (staged k/v tiles ~192 KB → ~96 KB) |
| `0002-extend_attention-lk608-sm80.v0.5.23.diff` | prefill/extend path: `Lq == 608 → BLOCK_DMODEL=1024, BLOCK_DPE=0`, and the Ampere tile shape forced to `(BLOCK_M, BLOCK_N) = (32, 16)` — the default `(32, 64)` needs ~192 KB and is a guaranteed crash |
| `0003`/`0004` `*.v0.5.18.patch` | the original pre-flight patch set against pip sglang 0.5.18, with the pre-registered reasoning |

**Why this needs care (pre-registered in `0003`, vindicated by r1-r24):**
the 0.4B Kimi-K3 smoke test used `Lk = 160` (128 + 32). Its patch shape does
**not** transfer: `(512, 96)` is not a power of two and never compiles;
`(512, 128)` compiles and **silently drops the last 64 latent dims**. The
full model's 608 must be 1024 + 0, with the shared-memory pressure handled on
the N axis instead.

Behavior on Hopper/Blackwell is unchanged: every clamp is gated on
`Lk/Lq == 608` and/or CUDA capability 8.x.
