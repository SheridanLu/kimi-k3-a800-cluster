#!/usr/bin/env bash
# Clean baseline benchmark: block external traffic to 8100, run bench, unblock.
# Keeps 192.0.2.0/24 (cluster) and loopback; drops all other sources.
set -uo pipefail

OUT="/mnt/nvme/k31-gpu-latency-20261214/evidence/baseline-original"
RECIPE="/mnt/nvme/k31-recipe"
LAYOUT="$RECIPE/multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark.env"
CONTAINER="k31-smoke2-n0"
PORT=8100

log() { echo "[$(date -Iseconds)] $*"; }
mkdir -p "$OUT"

API_KEY=$(grep -o "\-\-api-key [^ ]*" "$LAYOUT" | head -1 | awk '{print $2}')
[[ -z "$API_KEY" ]] && { log "FATAL: no api key"; exit 1; }

cleanup() {
  iptables -D INPUT -p tcp --dport "$PORT" -j DROP 2>/dev/null
  iptables -D INPUT -p tcp --dport "$PORT" -s 127.0.0.0/8 -j ACCEPT 2>/dev/null
  iptables -D INPUT -p tcp --dport "$PORT" -s 192.0.2.0/24 -j ACCEPT 2>/dev/null
  systemctl start k31-watchdog.timer
  log "CLEANUP_DONE watchdog=$(systemctl is-active k31-watchdog.timer) ext_block=removed"
}
trap 'cleanup' EXIT

log "CLEAN_BASELINE_BEGIN"

# 1. stop watchdog during measurement
systemctl stop k31-watchdog.timer
log "WATCHDOG_STOPPED"

# 2. block external traffic to 8100 (allow loopback + cluster subnet)
iptables -I INPUT 1 -p tcp --dport "$PORT" -s 192.0.2.0/24 -j ACCEPT
iptables -I INPUT 2 -p tcp --dport "$PORT" -s 127.0.0.0/8 -j ACCEPT
iptables -I INPUT 3 -p tcp --dport "$PORT" -j DROP
log "EXT_BLOCK_APPLIED rules:"
iptables -L INPUT -n --line-numbers | head -6 | sed 's/^/  /'

# 3. run benchmark
log "BENCH_BEGIN"
docker exec "$CONTAINER" python3 -m vllm.entrypoints.cli.main bench serve \
  --host 127.0.0.1 --port "$PORT" \
  --header "Authorization=Bearer $API_KEY" \
  --trust-remote-code \
  --num-prompts 64 --max-concurrency 16 \
  --dataset-name random --random-input-len 512 --random-output-len 256 \
  --temperature 0 --seed 42 \
  > "$OUT/bench-result-clean.txt" 2>&1
RC=$?
log "BENCH_END rc=$RC"

# 4. verify no external hits during window
EXT_HITS=$(docker logs --since 15m "$CONTAINER" 2>&1 | grep -vE "127.0.0.1|::1" | grep -c "HTTP/1.1\"" || true)
log "EXTERNAL_HITS_DURING_BENCH=$EXT_HITS"

if [[ $RC != 0 ]]; then
  log "BENCH_FAILED tail:"
  tail -30 "$OUT/bench-result-clean.txt" | sed 's/^/  /'
  exit 1
fi

log "=== CLEAN BASELINE RESULT ==="
grep -E "Request throughput|Output token throughput|Total token throughput|Mean TTFT|Median TTFT|Mean TPOT|Median TPOT|Mean ITL|Median ITL|Acceptance rate|Acceptance length" "$OUT/bench-result-clean.txt"
log "CLEAN_BASELINE_COMPLETE"
