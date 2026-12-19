#!/bin/bash
# Unattended, on target TAG (pro5000 or 5880), from 03:00 +0800 on 2026-12-19 once the GPU has
# been idle (no blender process, under 1 GB in use) for 10 minutes: three calibrations per model
# with the current code, plans A and B (sha256 logged before any truth), then the 16 truths.
# Blender is checked every 5 s during every calibration and run: a step that saw it is kept as
# *_busyN and redone (at most 3 tries). Gives up if the host is not idle by 06:00.
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/engconfirm2/$T; mkdir -p $d/cal $d/runs/l3 $d/runs/q7 $d/runs/q15; L=$d/night.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
busy() { pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) blender $(pgrep -xc blender)"; }
wait_free() { quiet=0; while [ $quiet -lt ${2:-10} ]; do
    if busy; then quiet=0; else quiet=$((quiet + 1)); fi
    [ "$(date +%s)" -gt "$1" ] && return 1; sleep 60; done; return 0; }
serve() { busy && { log "host busy before $2; waiting; $(state)"; wait_free $(( $(date +%s) + 14400 )) 2 || return 1; }
  CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$1 --served-model-name $1 --port 8700 > $2 2>&1 < /dev/null &
  echo $! > $d/pid
  for i in $(seq 1 200); do curl -sf localhost:8700/v1/models >/dev/null && return 0; sleep 3; done; return 1; }
stop() { kill $(cat $d/pid) 2>/dev/null
  for i in $(seq 1 30); do curl -sf localhost:8700/v1/models >/dev/null || break; sleep 2; done
  for i in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done; }
watched() { rm -f $d/busy; "$@" & c=$!   # run a command, noting blender if it appears
  while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done
  wait $c; }
MODEL() { case $1 in l3) echo Meta-Llama-3-8B-Instruct;; q7) echo Qwen2.5-7B-Instruct;; q15) echo Qwen2.5-1.5B-Instruct;; esac; }

log "armed; $(state)"
start=$(date -d '2026-12-19 03:00 +0800' +%s); now=$(date +%s); [ $now -lt $start ] && sleep $((start - now))
log "03:00 check; $(state)"
wait_free $(date -d '2026-12-19 06:00 +0800' +%s) || { log "BUSY-ABORT: host not idle by 06:00; $(state)"; exit 1; }
log "idle for 10 minutes, starting; $(state)"

for tag in l3 q7 q15; do for k in 1 2 3; do
  for try in 1 2 3; do
    serve $(MODEL $tag) $d/cal/server_${tag}$k.log || { log "$tag$k try $try: server did not start"; stop; continue; }
    log "$tag$k calibrate; $(state)"
    watched python3 -m kvscope twin calibrate http://localhost:8700 --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1
    rc=$?; stop
    if [ -f $d/busy ]; then rc=9; for f in $d/cal/${tag}cal$k.json $d/cal/${tag}cal$k.log; do [ -f $f ] && mv $f ${f}_busy$try; done; fi
    log "$tag$k exit $rc (9 = blender seen, redone)"; [ $rc -eq 0 ] && break
  done
done; done
ls $d/cal/*cal[123].json | wc -l | grep -qx 9 || { log "CAL-INCOMPLETE"; exit 1; }

log "predicting"; python3 $D/engconfirm2/make_plans.py $d >> $L 2>&1
for f in $d/plan_*.json; do log "plan $(basename $f) sha256 $(sha256sum $f | cut -c1-12) written $(date -r $f '+%T')"; done
log "PLANS-DONE"

for tag in l3 q7 q15; do
  for key in $(python3 -c "import json;print(' '.join(s['key'] for s in json.load(open('$d/plan_A_$tag.json'))['scenarios']))"); do
    for try in 1 2 3; do
      serve $(MODEL $tag) $d/runs/server_${tag}_$key.log || { log "$tag $key try $try: server did not start"; stop; continue; }
      log "$tag $key start; $(state)"
      watched python3 -m kvscope validate run $d/plan_A_$tag.json http://localhost:8700 --out-dir $d/runs/$tag --only $key \
        --seeds 1 --client-procs 4 > $d/runs/run_${tag}_$key.log 2>&1
      rc=$?; stop
      ok=$(python3 -c "import json;r=json.load(open('$d/runs/$tag/${key}_s1.json'));print(1 if (r.get('max_sustainable_rate') or 0)>0 else 0)" 2>/dev/null)
      [ -f $d/busy ] && ok=busy
      log "$tag $key done rc $rc valid ${ok:-0}; $(state)"
      [ "$ok" = 1 ] && break
      [ -f $d/runs/$tag/${key}_s1.json ] && mv $d/runs/$tag/${key}_s1.json $d/runs/${tag}_${key}_s1_invalid$try.json
      mv $d/runs/run_${tag}_$key.log $d/runs/run_${tag}_${key}_invalid$try.log
    done
  done
done
log "NIGHT-DONE"
