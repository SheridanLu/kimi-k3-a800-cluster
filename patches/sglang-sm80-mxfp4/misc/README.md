# misc — smaller fixes

| file | content |
|---|---|
| `0001-memory_pool-DSATokenToKVPool-get_v_head_dim.snippet.py` | `DSATokenToKVPool.get_v_head_dim()` shim: the Triton attention backend's "mamba-ish" branch calls `get_v_head_dim()` on the KV pool; a mamba2 config served by a plain MHA pool has no such method, so the pool reports its uniform `v_head_dim` directly. (No pristine baseline was retained for `memory_pool.py`, so this is recorded as the current snippet rather than a diff.) |

Support scripts kept in `/tmp/k3p023` during the work (field-alias probes,
class-swap probes, `fix_getvhd*.py`) were single-shot exploit-and-verify
scripts; their effect is fully captured by `backport-k31/0001` and the
snippet above, so they are not reproduced here.
