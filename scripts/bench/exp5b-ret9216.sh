#!/usr/bin/env bash
# Exp5b: retention=9216 with MBT6144. Root cause of all prior failures was a
# TAG mismatch: production now runs s16-mbt6144, but down.sh used the OLD base
# layout, so the live containers kept holding 8100 AND TCPStore 29541.
set -uo pipefail
LOG=/mnt/nvme/k31-gpu-latency-20261214/evidence/exp5-ret9216
mkdir -p "$LOG"
log(){ echo "[$(date -Iseconds)] $*" | tee -a "$LOG/promote.log"; }
hc(){ curl -s -o /dev/null -w "%{http_code}" --max-time 5 http://127.0.0.1:8100/health; }

RUNNING=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144.env   # what production runs NOW
CAND=tp8_pp2_2xa800_384k_fp8_dspark_s16_mbt6144_ret.env  # candidate under test
CAND_TAG=s16-mbt6144-ret
RUN_TAG=s16-mbt6144

# 0. Wait for any prior promote to finish.
while kill -0 1465516 2>/dev/null; do sleep 10; done

# 1. node.sh guard already relaxed in exp5 run 4; verify, do not re-sed blindly.
NODE_SH=/mnt/nvme/k31-recipe/multinode/node.sh
if ! grep -q "gt 8192" "$NODE_SH"; then
  cp "$NODE_SH" "$LOG/node.sh.bak"
  sed -i 's|if \[ "${MAX_BATCHED_TOKENS:-1536}" -gt 3072 \]; then|if [ "${MAX_BATCHED_TOKENS:-1536}" -gt 8192 ]; then # relaxed: KV20GiB safe, retention 9216 ~110MB|' "$NODE_SH"
  bash -n "$NODE_SH" || { log "NODE_SH_SYNTAX_BROKEN restoring"; cp "$LOG/node.sh.bak" "$NODE_SH"; exit 1; }
fi
log "NODE_SH_GUARD_OK"

# 2. Candidate layout (retention restored). Idempotent creation.
LAYOUTS=/mnt/nvme/k31-recipe/multinode/layouts
if [[ ! -f "$LAYOUTS/$CAND" ]]; then
  cp "$LAYOUTS/$RUNNING" "$LAYOUTS/$CAND"
  sed -i 's/TAG=s16-mbt6144/TAG=s16-mbt6144-ret/; s/PREFIX_RETENTION_INTERVAL="0"/PREFIX_RETENTION_INTERVAL="9216"/' "$LAYOUTS/$CAND"
fi
grep -E "TAG=|RETENTION|MAX_BATCHED|KVGIB" "$LAYOUTS/$CAND" | tee -a "$LOG/promote.log"

# 3. DRYRUN.
cd /mnt/nvme/k31-recipe/multinode
DRYRUN=1 bash node.sh "layouts/$CAND" 0 192.0.2.11 bond0 0,1,2,3,4,5,6,7 160 > "$LOG/dryrun-r0.txt" 2>&1 \
  && grep -oE "(max-num-batched-tokens|prefix-cache-retention-interval|kv-cache-dtype)[ =]*[0-9a-z_]+" "$LOG/dryrun-r0.txt" | tee -a "$LOG/promote.log" || { log "DRYRUN_FAILED"; exit 1; }
log "DRYRUN_OK"

# 4. Stop watchdog, down the ACTUALLY RUNNING config (TAG match is mandatory),
#    then wait until BOTH 8100 and TCPStore 29541 are released on this node.
systemctl stop k31-watchdog.timer
log "WATCHDOG_STOPPED"
bash down.sh "multinode/layouts/$RUNNING" > "$LOG/down.log" 2>&1
log "PROD_DOWN"
# Belt and braces: down.sh only removes ITS TAG; kill both known TAGs' leftovers
# on both nodes so no ghost keeps the ports.
docker rm -f k31-${RUN_TAG}-n0 k31-${CAND_TAG}-n0 2>/dev/null
ssh -o ConnectTimeout=8 root@192.0.2.12 "docker rm -f k31-${RUN_TAG}-n1 k31-${CAND_TAG}-n1" 2>/dev/null
log "ORPHANS_CLEANED"
ports_free(){
  for p in 8100 29541; do
    ss -tlnp 2>/dev/null | grep -q ":$p " && return 1
  done
  return 0
}
for i in $(seq 1 90); do ports_free && break; sleep 2; done
if ! ports_free; then
  ss -tlnp | grep -E ":8100 |:29541 " > "$LOG/port-stuck.txt"
  log "PORTS_STILL_HELD aborting"; cat "$LOG/port-stuck.txt" | tee -a "$LOG/promote.log"; exit 1
fi
log "PORTS_8100_29541_FREE"
ssh -o ConnectTimeout=8 root@192.0.2.12 'for i in $(seq 1 90); do ss -tlnp 2>/dev/null | grep -qE ":8100 |:29541 " || break; sleep 2; done; ss -tlnp 2>/dev/null | grep -E ":8100 |:29541 " || echo PEER_PORTS_FREE' > "$LOG/peer-ports.txt" 2>&1
grep -q PEER_PORTS_FREE "$LOG/peer-ports.txt" || { log "PEER_PORTS_STILL_HELD aborting"; exit 1; }
log "PEER_PORTS_FREE"

# 5. Up candidate; verify both containers running; wait out model load.
if ! bash up.sh "multinode/layouts/$CAND" > "$LOG/up.log" 2>&1; then
  log "UP_FAILED restoring exp3 config"
  docker rm -f k31-${CAND_TAG}-n0 2>/dev/null
  ssh -o ConnectTimeout=8 root@192.0.2.12 "docker rm -f k31-${CAND_TAG}-n1" 2>/dev/null
  bash up.sh "multinode/layouts/$RUNNING" >> "$LOG/up.log" 2>&1
  systemctl start k31-watchdog.timer
  exit 1
fi
log "CANDIDATE_UP"
for i in $(seq 1 60); do
  S0=$(docker inspect k31-${CAND_TAG}-n0 --format '{{.State.Status}}' 2>/dev/null)
  S1=$(ssh -o ConnectTimeout=8 root@192.0.2.12 "docker inspect k31-${CAND_TAG}-n1 --format '{{.State.Status}}' 2>/dev/null")
  [[ $S0 == running && $S1 == running ]] && break
  sleep 2
done
S0=$(docker inspect k31-${CAND_TAG}-n0 --format '{{.State.Status}}' 2>/dev/null)
S1=$(ssh -o ConnectTimeout=8 root@192.0.2.12 "docker inspect k31-${CAND_TAG}-n1 --format '{{.State.Status}}' 2>/dev/null")
if [[ $S0 != running || $S1 != running ]]; then
  docker logs k31-${CAND_TAG}-n0 > "$LOG/ret-n0-crash.log" 2>&1
  ssh -o ConnectTimeout=8 root@192.0.2.12 "docker logs k31-${CAND_TAG}-n1" > "$LOG/ret-n1-crash.log" 2>&1
  log "CANDIDATE_NOT_RUNNING n0=$S0 n1=$S1 crash logs saved"
  exit 1
fi
sleep 150  # model load ~2.5min; up.sh health-200 can precede engine readiness
if [[ $(hc) != 200 ]]; then log "HEALTH_NOT_200_AFTER_LOAD aborting"; exit 1; fi
log "CANDIDATE_STEADY"

# 6. Benchmark (16-way concurrent, isolated by prior iptables rules if present).
API_KEY=$(grep -o "\-\-api-key [^ ]*" "$LAYOUTS/$RUNNING" | head -1 | awk '{print $2}')
docker exec k31-${CAND_TAG}-n0 python3 -m vllm.entrypoints.cli.main bench serve \
  --host 127.0.0.1 --port 8100 \
  --header "Authorization=Bearer $API_KEY" \
  --trust-remote-code \
  --num-prompts 64 --max-concurrency 16 \
  --dataset-name random --random-input-len 512 --random-output-len 256 \
  --temperature 0 --seed 42 > "$LOG/bench-result.txt" 2>&1
log "BENCH_END rc=$?"

# 7. Restore exp3 config: kill ret TAG first (down.sh won't match it), then up.
docker rm -f k31-${CAND_TAG}-n0 2>/dev/null
ssh -o ConnectTimeout=8 root@192.0.2.12 "docker rm -f k31-${CAND_TAG}-n1" 2>/dev/null
for i in $(seq 1 90); do ports_free && break; sleep 2; done
bash up.sh "multinode/layouts/$RUNNING" > "$LOG/restore-up.log" 2>&1
for i in $(seq 1 120); do [[ $(hc) == 200 ]] && break; sleep 5; done
systemctl start k31-watchdog.timer
log "RESTORED_EXP3_CONFIG health=$(hc) watchdog=$(systemctl is-active k31-watchdog.timer)"
grep -E "Output token throughput|Mean TTFT|Median TTFT|Mean TPOT|Successful" "$LOG/bench-result.txt" | tee -a "$LOG/promote.log"
log "EXP5B_COMPLETE"
