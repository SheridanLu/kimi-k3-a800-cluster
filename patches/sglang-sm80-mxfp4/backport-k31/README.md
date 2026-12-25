# backport-k31 — Kimi-K3.1 config normalization

sglang 0.5.23 knew the model class `kimi_k3` but not the `kimi_k31` checkpoint
variant. The K3.1 config carries DSA (deep-sparse-attention) parameters at a
different nesting level than upstream code expects, and the draft-model path
needs config plumbing that 0.5.23 simply does not have.

| file | content |
|---|---|
| `0001-configs-model_config.py.diff` | ModelConfig: `kimi_k31` model_type registration, DSA-layer enumeration, `is_dflash_mla_draft` resolution branch (without it the draft model built an **MHA** KV pool and wrote MLA latents into it — crash on first verify), hybrid-arch fallback wiring |
| `0002-configs-kimi_k3.py.diff` | `KimiK31Config(KimiK3Config)`: hoists the DSA top-level keys (`index_topk`, `index_n_heads`, `index_head_dim`, `index_topk_freq`, `index_skip_topk_offset`) from `text_config` where downstream code reads them |
| `0003-arg_groups-overrides.py.diff` | Server-arg override table: DFLASH speculative algorithm plumbing, `--enable-spec-pp` validation gate (rejects DFLASH without PP>1 and vice versa), draft-model backend pinning to triton |
| `0004-models-kimi_k3.py.diff` | Model class swap for the K3.1 architecture, per-layer DSA aux-hidden piggy-back (`get_pp_proxy_dflash_aux_keys`), PP receive-point row alignment (`residual[:hidden.shape[0]]`) |
| `0005-configs-hybrid_arch.py.current` | Full copy: `kimi_linear_config` gains a `model_type` string fallback next to the `isinstance` check — the shipped config's `text_config` does not always deserialize to a real `KimiLinearConfig` instance |

Two themes worth calling out:

1. **Field aliases.** The K3.1 HF config nests DSA keys one level deeper than
   the sglang reader expects. Every consumer was patched to read through the
   alias table rather than editing the checkpoint JSON.
2. **Class swap.** `model_type: kimi_k31` maps to a subclass that only adds
   DSA on top of `kimi_k3`; without the registration the loader falls back to
   the base class and silently skips the DSA layers.
