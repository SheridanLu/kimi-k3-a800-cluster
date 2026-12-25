# Findings and debugging log (2026-12-01 → 12-03)

Chronological record of what was tried, what failed and why. Useful mostly to avoid
repeating dead ends.

## 1. Weight acquisition

- `huggingface.co` is unreachable from these hosts; `hf-mirror.com` and
  `modelscope.cn` work.
- ModelScope via `modelscope download --model ... --max-workers 24` was used.
  Observed throughput varied between ~13 MB/s and ~67 MB/s depending on time of day;
  the 67 MB/s peak appeared in the evening. Side effect: ~1200 connection resets and
  retries over the full download, but every shard eventually completed.
- Interrupted downloads resume (ModelScope uses HTTP Range and leaves
  `*.incomplete` files); a restarted job does not re-download finished shards.
- 96 shards ≈ 1561 GB. sha256 verified against the ModelScope manifest:
  113 files OK, 0 bad. **Verify hashes before loading** — a truncated shard produces
  silently wrong weights rather than a load error.

## 2. Transfer between nodes

- Disks are **not** shared; there is no NFS/Lustre. Each node needs its own copy.
- `192.0.2.0/24` (`bond0`, 25 GbE) is the working inter-node path.
- Single-stream `rsync` over SSH measured ~256 MB/s. Four parallel `dd | ssh`
  streams measured ~2048 MB/s, so the single-stream limit was SSH, not the link.
  Final transfer used `xargs -P 8 rsync` per file with `-c aes128-gcm@openssh.com`.
- The download target was a freshly formatted 3.5 TB NVMe on 182 (`/data`).

## 3. Why the 0.4B smoke test did not de-risk K3.1

The earlier `Kimi-K3-0.40B-MXFP4` smoke test passed on this stack, but that model is
derived from **Kimi-K3**:

```
architectures  KimiK3ForConditionalGeneration    index_topk = None
model_type     kimi_k3                          dsa_config = absent
```

K3.1 Pro reports `KimiK31ForConditionalGeneration` / `kimi_k31` and carries
`dsa_config` with 24 sparse-attention layers. The smoke test therefore exercised
KDA + MLA + MXFP4 MoE, and touched **none** of the DSA code path. Its pass says
nothing about K3.1.

## 4. Version wall

| Attempt | Result |
|---|---|
| `sglang 0.5.23` (stock) | `ValueError: Cannot find model module. 'KimiK31ForConditionalGeneration' is not a registered model` |
| `pip install sglang==1.0.0` | `No matching distribution found` — wheels are `manylinux_2_34`, hosts are glibc 2.31 (Ubuntu 20.04) |
| Docker `lmsysorg/sglang:dev-k31pro-agentx` | pulled successfully, but built on CUDA 13.0 |

CUDA 13 was confirmed from the extracted image layer
(`/var/lib/docker/overlay2/*/diff/usr/local/cuda-13.0`) and from
`Build cuda_13.0.r13.0/compiler.36424714_0` inside `nvcc --version`. Driver 550
supports up to CUDA 12.4; CUDA 13 requires 580+.

Upstream context (verified via GitHub API):

- PR #48415 `[Feat] model: Add basic Kimi-K3.1 support (NV, AMD)` — merged
  2026-11-04, **37 files, +576/−168**, including `triton_sparse_mla.py` (+105/−51),
  `dsa_indexer.py` (+80/−34), `arg_groups`, memory pools. It does not add a separate
  `kimi_k31.py`; it extends `models/kimi_k3.py` (+24/−1) and the config layer.
- PR #49411 `Kimi-K3.1 kernel changes split out of #48414` — merged 2026-11-10.

## 5. RoCE (200 Gb) does not work between these nodes

Each node has 4 `mlx5_ib*` ports exposed as `ens4-7`, 200 Gb, MTU 5500, RoCE v1/v2
GIDs present, all `PORT_ACTIVE`.

Addressing: each port has a `/31` (182: .9/.11/.13/.15, 181: .1/.3/.5/.7,
184: .17/.19/.21/.23). A `/31` means "us + one peer", so ports are not in a shared
broadcast domain by construction.

Test performed: a temporary address (`6.0.6.200/24` on 182, `6.0.6.201/24` on 181)
was added to every port and all **16 port pairings** were pinged. None responded.
The peer address of each port (e.g. `6.0.6.8` from 182) does answer, so the link and
the switch port are alive; the switch simply does not bridge these ports.

RDMA-level test was blocked separately: `ibv_rc_pingpong` needs a TCP control channel
(port 18515) which the host firewall rejects. Even with that open, L2 isolation would
remain the blocker.

Conclusion: RoCE requires the data centre to place these ports in one VLAN/subnet
(and ideally enable PFC/ECN). It cannot be fixed from inside the hosts.

## 6. Firewall

All three nodes had `INPUT` ending in `REJECT` with only port 22 allowed. PP3 needs
the bootstrap port and NCCL's ephemeral range, so per-node rules were added scoped to
the internal subnet:

```bash
iptables -I INPUT 1 -s 192.0.2.0/24 -p tcp --dport 20000:20100 -j ACCEPT
iptables -I INPUT 2 -s 192.0.2.0/24 -p tcp --dport 32768:60999 -j ACCEPT
iptables -I INPUT 3 -s 192.0.2.0/24 -p udp --dport 32768:60999 -j ACCEPT
```

These are runtime rules only (not persisted) and are scoped to the internal subnet.

## 7. MP4/geometry notes

The `Lk == 160` branch in `decode_attention.py` fixes the 0.4B smoke model only
(`kv_lora_rank 128 + rope 32`). Full K3.1 is the 576 geometry and does not use it.
The real invariant in that kernel is `BLOCK_DMODEL == BLOCK_DV == kv_lora_rank` on
the MLA path, because `v = tl.trans(k)` and the accumulator is sized by `BLOCK_DV`.

## 8. Measurement traps hit along the way

- Summing `bond0` **and** its member interfaces in `/proc/net/dev` double counts.
  This produced a false "half the bandwidth is wasted on retries" conclusion.
  Count the bond only, or the physical members only.
- `pgrep -f <pattern>` matches the ssh command that carries the pattern, producing
  phantom process counts and occasionally killing the session itself. Use explicit
  PIDs for kills.
- `docker pull` progress is not written to a redirected log without a TTY; use
  `script -q -c` if progress lines are needed.
