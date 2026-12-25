#!/usr/bin/env bash
# Experiment 2: socket + MAX_SEQS=16 (single variable vs production).
# Same protocol as v14 + external traffic blocked during benchmark.
set -uo pipefail

RECIPE="/mnt/nvme/k31-recipe"
MULTI="$RECIPE/multinode"
LAYOUT_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark_s16.env"
BASE_LAYOUT_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark.env"
OUT="/mnt/nvme/k31-gpu-latency-20261214/evidence/exp2-socket-s16"
PEER="root@192.0.2.12"
PORT=8100
CONTAINER_N0="k31-socket-s16-n0"
CONTAINER_N1="k31-socket-s16-n1"

log() { echo "[$(date -Iseconds)] $*"; }
mkdir -p "$OUT"

API_KEY=$(grep -o "\-\-api-key [^ ]*" "$MULTI/layouts/tp8_pp2_2xa800_384k_fp8_dspark.env" | head -1 | awk '{print $2}')
[[ -z "$API_KEY" ]] && { log "FATAL: no api key"; exit 1; }
log "EXP2_BEGIN api_key_len=${#API_KEY}"

save_logs() {
  docker logs "$CONTAINER_N0" > "$OUT/n0-docker.log" 2>&1 || true
  ssh -n -o ConnectTimeout=8 "$PEER" "docker logs $CONTAINER_N1 > /tmp/n1-docker.log 2>&1" >/dev/null 2>&1 || true
  scp -q -o ConnectTimeout=8 "$PEER:/tmp/n1-docker.log" "$OUT/n1-docker.log" 2>/dev/null || true
}

restore() {
  log "RESTORE_BEGIN"
  save_logs
  docker rm -f "$CONTAINER_N0" >/dev/null 2>&1 || true
  ssh -n -o ConnectTimeout=8 "$PEER" "docker rm -f $CONTAINER_N1" >/dev/null 2>&1 || true
  cd "$MULTI"
  bash up.sh "$BASE_LAYOUT_REL" >> "$OUT/restore-up.log" 2>&1
  cd /
  for i in $(seq 1 90); do
    C=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://127.0.0.1:$PORT/health")
    [[ "$C" == "200" ]] && break
    sleep 5
  done
  systemctl start k31-watchdog.timer
  log "RESTORE_OK health=$C watchdog=$(systemctl is-active k31-watchdog.timer)"
}
trap 'log "TRAP_FIRED"; restore' EXIT

# 1. stop watchdog
systemctl stop k31-watchdog.timer
log "WATCHDOG_STOPPED"

# 2. down production
cd "$MULTI"
bash down.sh "$BASE_LAYOUT_REL" > "$OUT/prod-down.log" 2>&1 || { log "PROD_DOWN_FAILED"; exit 1; }
cd /
sleep 3
ss -lnt | grep -q ":29500" && { log "PORT_29500_BUSY"; exit 1; }
log "PROD_DOWN"

# 3. up candidate (single up.sh manages both nodes)
cd "$MULTI"
bash up.sh "$LAYOUT_REL" > "$OUT/candidate-up.log" 2>&1 || { log "CANDIDATE_UP_FAILED"; exit 1; }
cd /
log "CANDIDATE_UP_DONE"

# 4. wait health
HEALTH_OK=""
for i in $(seq 1 120); do
  C=$(curl -s -o /dev/null -w "%{http_code}" --max-time 5 "http://127.0.0.1:$PORT/health")
  [[ "$C" == "200" ]] && { HEALTH_OK=1; break; }
  sleep 5
done
[[ -z "$HEALTH_OK" ]] && { log "CANDIDATE_HEALTH_TIMEOUT"; save_logs; exit 1; }
log "CANDIDATE_HEALTH_200"

# 5. block external traffic
iptables -I INPUT 1 -p tcp --dport "$PORT" -s 192.0.2.0/24 -j ACCEPT
iptables -I INPUT 2 -p tcp --dport "$PORT" -s 127.0.0.0/8 -j ACCEPT
iptables -I INPUT 3 -p tcp --dport "$PORT" -j DROP
log "EXT_BLOCK_APPLIED"

# 6. benchmark
log "BENCH_BEGIN"
docker exec "$CONTAINER_N0" python3 -m vllm.entrypoints.cli.main bench serve \
  --host 127.0.0.1 --port "$PORT" \
  --header "Authorization=Bearer $API_KEY" \
  --trust-remote-code \
  --num-prompts 64 --max-concurrency 16 \
  --dataset-name random --random-input-len 512 --random-output-len 256 \
  --temperature 0 --seed 42 \
  > "$OUT/bench-result.txt" 2>&1
RC=$?
log "BENCH_END rc=$RC"

# 7. verify no external hits during bench window
EXT_HITS=$(docker logs --since 10m "$CONTAINER_N0" 2>&1 | grep -vE "127.0.0.1|::1" | grep -c "HTTP/1.1\"" || true)
log "EXTERNAL_HITS_NOTE=$EXT_HITS (window includes pre-block)"

if [[ $RC != 0 ]]; then
  log "BENCH_FAILED tail:"
  tail -30 "$OUT/bench-result.txt" | sed 's/^/  /'
  exit 1
fi

log "=== EXP2 RESULT (socket + MAX_SEQS=16) ==="
grep -E "Request throughput|Output token throughput|Total token throughput|Mean TTFT|Median TTFT|Mean TPOT|Median TPOT|Mean ITL|Median ITL|Acceptance rate|Acceptance length" "$OUT/bench-result.txt"
log "EXP2_COMPLETE"
