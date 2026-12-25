#!/usr/bin/env bash
# Promote exp3 config (socket + s16 + MBT6144 + KV20) to production.
set -uo pipefail
LOG=/mnt/nvme/k31-gpu-latency-20261214/evidence/promote-s16-mbt6144
mkdir -p "$LOG"
log(){ echo "[$(date -Iseconds)] $*" | tee -a "$LOG/promote.log"; }
MULTI=/mnt/nvme/k31-recipe/multinode
NEW_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144.env"
OLD_REL="multinode/layouts/tp8_pp2_2xa800_384k_fp8_dspark.env"
BASE_URL=http://127.0.0.1:8100/health
hc(){ curl -s -o /dev/null -w "%{http_code}" --max-time 5 "$BASE_URL"; }

# 0. Wait until the exp4 controller finished its restore and service is steady.
while kill -0 1459563 2>/dev/null; do sleep 10; done
until [[ $(hc) == 200 ]]; do sleep 10; done
log "BASELINE_STEADY"

# 1. Stop watchdog before touching the service.
systemctl stop k31-watchdog.timer
[[ $(systemctl is-active k31-watchdog.timer) != active ]] || { log "WATCHDOG_STILL_ACTIVE"; exit 1; }
log "WATCHDOG_STOPPED"

cd "$MULTI"
# 2. Down current (original) production.
bash down.sh "$OLD_REL" > "$LOG/down.log" 2>&1
log "OLD_DOWN rc=$?"

# 3. Up new production config.
if ! bash up.sh "$NEW_REL" > "$LOG/up.log" 2>&1; then
  log "UP_FAILED rolling back to original layout"
  bash up.sh "$OLD_REL" >> "$LOG/up.log" 2>&1
  exit 1
fi
log "NEW_UP_DONE"

# 4. Verify health on the new config.
for i in $(seq 1 60); do
  [[ $(hc) == 200 ]] && break
  sleep 5
done
if [[ $(hc) != 200 ]]; then
  log "HEALTH_FAILED rolling back"
  bash down.sh "$NEW_REL" >> "$LOG/down.log" 2>&1
  bash up.sh "$OLD_REL" > "$LOG/rollback-up.log" 2>&1
  exit 1
fi
log "NEW_HEALTH_200"

# 5. Point the watchdog at the promoted layout (crash-restart must use new config).
sed -i "s|^LAYOUT_REL=.*|LAYOUT_REL=\"$NEW_REL\"|" /usr/local/sbin/k31-watchdog.sh
grep -n "^LAYOUT_REL" /usr/local/sbin/k31-watchdog.sh | tee -a "$LOG/promote.log"

# 6. Re-enable watchdog.
systemctl start k31-watchdog.timer
[[ $(systemctl is-active k31-watchdog.timer) == active ]] || { log "WATCHDOG_START_FAILED"; exit 1; }
log "PROMOTE_COMPLETE $(docker inspect k31-s16-mbt6144-n0 --format '{{.State.Status}} restarts={{.RestartCount}}') $(docker inspect k31-s16-mbt6144-n1 --format '{{.State.Status}}' 2>/dev/null || ssh -o ConnectTimeout=8 root@192.0.2.12 "docker inspect k31-s16-mbt6144-n1 --format '{{.State.Status}}'")"
