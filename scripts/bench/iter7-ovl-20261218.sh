#!/usr/bin/env bash
# iter7-ovl, 2026-12-18. Single window: pp-p2p-overlap shadow validation on cg16 base.
# Candidate = cg16 config + staged runtime (/mnt/nvme/k31-runtime-nightc4) overlaid
# with the 6 overlap files (phases 1-3: gates removed, PpP2POverlapSchedule,
# per-microbatch wire split, FULL-graph sync-copy gate). Layout adds:
#   --enable-dbo --dbo-schedule pp-p2p-overlap   (VLLM_PP_TRANSPORT=nccl already in ENGINE_ENV)
# Restore target = cg16 (267.80 tok/s baseline). Pre-registered gate:
#   step-time reduction >=10% to consider promotion.
set -uo pipefail
LOG=/mnt/nvme/k31-gpu-latency-20261214/evidence/iter7-20261218
PROD_MULTI=/mnt/nvme/k31-recipe/multinode
STG_MULTI=/mnt/nvme/k31-recipe-nightc4-20261217/multinode
RUNNING=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret_cg16.env
RESTORE_TO=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret_cg16.env
CAND=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret_cg16_ovl.env
TAG=s16-mbt6144-ret-cg16-ovl
PEER=root@192.0.2.12
mkdir -p "$LOG"
log(){ echo "[$(date -Iseconds)] $*" | tee -a "$LOG/driver.log"; }
hc(){ curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8100/health; }
ports_free(){ ! ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 "; }
PROD_DOWN=0

restore_cg16(){
  log "RESTORE_BEGIN to=$RESTORE_TO"
  # Save full engine logs BEFORE removing anything (500-traceback evidence).
  for c in $(docker ps -a --format "{{.Names}}" | grep -E "^k31-.*-n0$"); do
    docker logs "$c" > "$LOG/${c}-full.log" 2>&1
  done
  ssh -o ConnectTimeout=8 $PEER "mkdir -p /mnt/nvme/k31-gpu-latency-20261214/evidence/iter7-20261218; for c in \$(docker ps -a --format '{{.Names}}' | grep -E '^k31-.*-n1\$'); do docker logs \$c > /mnt/nvme/k31-gpu-latency-20261214/evidence/iter7-20261218/\${c}-full.log 2>&1; done" 2>/dev/null
  docker ps -a --format "{{.Names}}" | grep -E "^k31-.*-n0$" | xargs -r docker rm -f
  ssh -o ConnectTimeout=8 $PEER "docker ps -a --format '{{.Names}}' | grep -E '^k31-.*-n1\$' | xargs -r docker rm -f" 2>/dev/null
  for i in $(seq 1 90); do ports_free && break; sleep 2; done
  cd "$PROD_MULTI" && bash up.sh "multinode/layouts/$RESTORE_TO" >> "$LOG/restore-up.log" 2>&1
  for i in $(seq 1 120); do [[ $(hc) == 200 ]] && break; sleep 5; done
  systemctl start k31-watchdog.timer
  log "RESTORE_DONE health=$(hc) watchdog=$(systemctl is-active k31-watchdog.timer) containers=$(docker ps --format '{{.Names}}' | grep -c 'cg16-n0')"
}
trap 'restore_cg16; exit 1' INT TERM
trap 'if [[ $PROD_DOWN == 1 ]]; then restore_cg16; fi' EXIT

peer_container_running(){
  local name=$1 s1=""
  for r in 1 2 3; do
    s1=$(ssh -o ConnectTimeout=8 $PEER "docker inspect $name --format '{{.State.Status}}'" 2>/dev/null)
    [[ $s1 == running ]] && return 0
    sleep 5
  done
  return 1
}
block_external(){
  iptables -I INPUT 1 -s 192.0.2.0/24 -j ACCEPT -m comment --comment iter7-ovl
  iptables -I INPUT 2 -i lo -j ACCEPT -m comment --comment iter7-ovl
  iptables -I INPUT 3 -p tcp --dport 8100 -j DROP -m comment --comment iter7-ovl
  log "EXTERNAL_TRAFFIC_BLOCKED"
}
unblock_external(){
  while iptables -D INPUT -s 192.0.2.0/24 -j ACCEPT -m comment --comment iter7-ovl 2>/dev/null; do :; done
  while iptables -D INPUT -i lo -j ACCEPT -m comment --comment iter7-ovl 2>/dev/null; do :; done
  while iptables -D INPUT -p tcp --dport 8100 -j DROP -m comment --comment iter7-ovl 2>/dev/null; do :; done
  log "EXTERNAL_TRAFFIC_RESTORED rules_left=$(iptables-save | grep -c iter7-ovl)"
}

log "=== WINDOW_BEGIN cand=$TAG (base=cg16 + pp-p2p-overlap)"
PROD_DOWN=1
systemctl stop k31-watchdog.timer 2>/dev/null
cd "$PROD_MULTI"
bash down.sh "multinode/layouts/$RUNNING" > "$LOG/down.log" 2>&1
docker ps -a --format "{{.Names}}" | grep -E "^k31-.*-n0$" | xargs -r docker rm -f
ssh -o ConnectTimeout=8 $PEER "docker ps -a --format '{{.Names}}' | grep -E '^k31-.*-n1\$' | xargs -r docker rm -f" 2>/dev/null
for i in $(seq 1 90); do ports_free && break; sleep 2; done
if ! ports_free; then log "PORTS_STUCK abort"; exit 1; fi
ssh -o ConnectTimeout=8 $PEER 'for i in $(seq 1 90); do ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 " || break; sleep 2; done' 2>/dev/null
log "PORTS_FREE"

FAILED=0
cd "$STG_MULTI"
if ! REMOTE_REPO_DIR=/mnt/nvme/k31-recipe-nightc4-20261217 bash up.sh "multinode/layouts/$CAND" > "$LOG/up-$TAG.log" 2>&1; then
  log "UP_FAILED cand=$TAG"; FAILED=1
fi

if [[ $FAILED == 0 ]]; then
  sleep 150
  HEALTHY=0
  for i in $(seq 1 180); do
    [[ $(hc) == 200 ]] && { HEALTHY=1; break; }
    S0=$(docker inspect k31-$TAG-n0 --format '{{.State.Status}}' 2>/dev/null)
    if [[ $S0 != running ]]; then break; fi
    sleep 5
  done
  if [[ $HEALTHY != 1 ]]; then
    docker logs k31-$TAG-n0 > "$LOG/$TAG-n0-healthfail.log" 2>&1
    ssh -o ConnectTimeout=8 $PEER "docker logs k31-$TAG-n1" > "$LOG/$TAG-n1-healthfail.log" 2>&1
    log "HEALTH_NOT_200 cand=$TAG"; FAILED=1
  fi
fi

if [[ $FAILED == 0 ]]; then
  # overlap activation evidence
  docker logs k31-$TAG-n0 2>&1 | grep -iE "pp-p2p-overlap|dbo|PP_P2P" | tail -40 > "$LOG/$TAG-ovl-evidence.log"
  log "OVL_EVIDENCE lines=$(wc -l < "$LOG/$TAG-ovl-evidence.log")"
  block_external
  API_KEY=$(grep -o "\-\-api-key [^ ]*" "$PROD_MULTI/layouts/$RUNNING" | head -1 | awk '{print $2}')
  docker exec k31-$TAG-n0 python3 -m vllm.entrypoints.cli.main bench serve \
    --host 127.0.0.1 --port 8100 \
    --header "Authorization=Bearer $API_KEY" \
    --trust-remote-code \
    --num-prompts 64 --max-concurrency 16 \
    --dataset-name random --random-input-len 512 --random-output-len 256 \
    --temperature 0 --seed 42 > "$LOG/bench-$TAG.txt" 2>&1
  log "BENCH_END cand=$TAG rc=$?"
  # Full engine log right after bench: the 500-error traceback lives here.
  docker logs k31-$TAG-n0 > "$LOG/$TAG-n0-postbench.log" 2>&1
  ssh -o ConnectTimeout=8 $PEER "docker logs k31-$TAG-n1" > "$LOG/$TAG-n1-postbench.log" 2>&1
  log "FULL_LOGS_SAVED n0=$(wc -c < "$LOG/$TAG-n0-postbench.log")B n1=$(wc -c < "$LOG/$TAG-n1-postbench.log")B"
  unblock_external
  docker logs k31-$TAG-n0 2>&1 | grep -iE "Adaptive|accept" | tail -80 > "$LOG/$TAG-adaptive.log"
  grep -E "Output token throughput|Mean TTFT|Median TTFT|Mean TPOT|Acceptance" "$LOG/bench-$TAG.txt" > "$LOG/key-$TAG.txt"
  cat "$LOG/key-$TAG.txt" | tee -a "$LOG/driver.log"
  T=$(grep -oE "Output token throughput \(tok/s\): +[0-9.]+" "$LOG/bench-$TAG.txt" 2>/dev/null | grep -oE "[0-9.]+$")
  echo "$TAG THROUGHPUT=${T:-FAILED} (cg16=267.80 exp5b=254.73)" | tee -a "$LOG/summary.txt"
else
  unblock_external 2>/dev/null
  echo "$TAG FAILED" | tee -a "$LOG/summary.txt"
fi

restore_cg16
log "=== WINDOW_END cand=$TAG failed=$FAILED"
log "ALL_WINDOWS_COMPLETE"
exit 0
