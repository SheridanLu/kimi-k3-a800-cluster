#!/usr/bin/env bash
# Promote exp5b (retention=9216, 254.73 tok/s) to production.
# User directive: keep the best config each time — this one is now production.
set -uo pipefail
LOG=/mnt/nvme/k31-gpu-latency-20261214/evidence/promote-ret
mkdir -p "$LOG"
log(){ echo "[$(date -Iseconds)] $*" | tee -a "$LOG/promote.log"; }
hc(){ curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8100/health; }

RUNNING=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144.env       # current production (retention=0)
TARGET=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret.env    # new production (retention=9216)
TARGET_TAG=s16-mbt6144-ret

cd /mnt/nvme/k31-recipe/multinode

# 1. Stop watchdog, down current production, wait for port release (both nodes).
systemctl stop k31-watchdog.timer
log "WATCHDOG_STOPPED"
bash down.sh "multinode/layouts/$RUNNING" > "$LOG/down.log" 2>&1
log "PROD_DOWN"
docker rm -f k31-s16-mbt6144-n0 k31-${TARGET_TAG}-n0 2>/dev/null
ssh -o ConnectTimeout=8 root@192.0.2.12 "docker rm -f k31-s16-mbt6144-n1 k31-${TARGET_TAG}-n1" 2>/dev/null
ports_free(){ ! (ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 "); }
for i in $(seq 1 90); do ports_free && break; sleep 2; done
ports_free || { log "PORTS_STILL_HELD aborting"; exit 1; }
ssh -o ConnectTimeout=8 root@192.0.2.12 'for i in $(seq 1 90); do ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 " || break; sleep 2; done; ss -tlnp 2>/dev/null | grep -E ":8100 |:29541 " || echo PEER_PORTS_FREE' > "$LOG/peer-ports.txt" 2>&1
grep -q PEER_PORTS_FREE "$LOG/peer-ports.txt" || { log "PEER_PORTS_STILL_HELD aborting"; exit 1; }
log "PORTS_FREE_BOTH_NODES"

# 2. Up the ret config as production.
if ! bash up.sh "multinode/layouts/$TARGET" > "$LOG/up.log" 2>&1; then
  log "UP_FAILED rolling back to exp3"
  docker rm -f k31-${TARGET_TAG}-n0 2>/dev/null
  ssh -o ConnectTimeout=8 root@192.0.2.12 "docker rm -f k31-${TARGET_TAG}-n1" 2>/dev/null
  bash up.sh "multinode/layouts/$RUNNING" >> "$LOG/up.log" 2>&1
  systemctl start k31-watchdog.timer
  exit 1
fi
log "RET_UP"

# 3. Verify containers + health.
for i in $(seq 1 90); do [[ $(hc) == 200 ]] && break; sleep 5; done
if [[ $(hc) != 200 ]]; then log "HEALTH_TIMEOUT rolling back"; exit 1; fi
log "HEALTH_200"

# 4. Point the watchdog at the new production layout.
sed -i 's|LAYOUT_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144.env"|LAYOUT_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret.env"|' /usr/local/sbin/k31-watchdog.sh
grep -n "LAYOUT_REL" /usr/local/sbin/k31-watchdog.sh | head -1 | tee -a "$LOG/promote.log"
systemctl start k31-watchdog.timer
log "PROMOTED health=$(hc) watchdog=$(systemctl is-active k31-watchdog.timer)"
log "PROMOTE_RET_COMPLETE"
