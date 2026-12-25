#!/usr/bin/env bash
set -uo pipefail
LOG=/mnt/nvme/k31-gpu-latency-20261214/evidence/iter5-20261217
MULTI=/mnt/nvme/k31-recipe/multinode
CAND=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret_cg16.env
PEER=root@192.0.2.12
log(){ echo "[$(date -Iseconds)] $*" >> "$LOG/promote.log"; }
hc(){ curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8100/health; }
ports_free(){ ! ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 "; }
log "PROMOTE_BEGIN"
docker ps -a --format "{{.Names}}" | grep -E "^k31-" | xargs -r docker rm -f
ssh -o ConnectTimeout=8 $PEER "docker ps -a --format {{.Names}} | grep -E ^k31- | xargs -r docker rm -f" 2>/dev/null
for i in $(seq 1 90); do ports_free && break; sleep 2; done
log "PORTS_FREE master"
cd "$MULTI" && bash up.sh "multinode/layouts/$CAND" >> "$LOG/promote-up.log" 2>&1
log "UP_RC=$?"
for i in $(seq 1 180); do
  [[ $(hc) == 200 ]] && break
  S0=$(docker inspect k31-s16-mbt6144-ret-cg16-n0 --format "{{.State.Status}}" 2>/dev/null)
  [[ $S0 != running ]] && break
  sleep 5
done
log "PROMOTE_DONE health=$(hc) watchdog=$(systemctl is-active k31-watchdog.timer) containers=$(docker ps --format "{{.Names}}" | grep -c cg16)"
