#!/usr/bin/env python3
"""Passive sampler: real-traffic acceptance vs concurrency.
Samples vLLM metrics every 15s for 40min, buckets drafted/accepted deltas
by running-request count. Read-only, zero production impact."""
import urllib.request, time, json, collections

URL = "http://127.0.0.1:8100/metrics"
OUT = "/mnt/nvme/k31-gpu-latency-20261214/evidence/conc-accept-20261217"

def snap():
    txt = urllib.request.urlopen(URL, timeout=5).read().decode()
    d = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        try:
            k, v = line.rsplit(" ", 1)
            d[k] = d.get(k, 0) + float(v)
        except Exception:
            pass
    return (d.get("vllm:num_requests_running", 0),
            d.get("vllm:spec_decode_num_drafted_tokens_total", 0),
            d.get("vllm:spec_decode_num_accepted_tokens_total", 0))

rows = []
prev = snap()
t0 = time.time()
while time.time() - t0 < 2400:
    time.sleep(15)
    try:
        c = snap()
    except Exception:
        continue
    dd = c[1] - prev[1]
    ad = c[2] - prev[2]
    if dd > 0:
        rows.append((c[0], dd, ad))
    prev = c

b = collections.defaultdict(lambda: [0, 0])
for r, dd, ad in rows:
    k = max(1, min(16, int(round(r))))
    b[k][0] += dd
    b[k][1] += ad

print("running,drafted,accepted,accept_pct,samples")
for k in sorted(b):
    dd, ad = b[k]
    n = sum(1 for r, _, _ in rows if max(1, min(16, int(round(r)))) == k)
    if dd > 0:
        print(f"{k},{dd:.0f},{ad:.0f},{ad/dd*100:.1f},{n}")
    else:
        print(f"{k},0,0,n/a,{n}")

with open(OUT + "/passive-samples.json", "w") as f:
    json.dump(rows, f)
print("SAMPLER_DONE")
