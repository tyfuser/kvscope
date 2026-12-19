#!/bin/bash
# Like recal.sh, for named runs (e.g. q73 q151), and stricter: blender is watched every 5 s for the
# whole calibration; a run that saw it is kept as *.busy and redone. Waits for an idle host first.
D=/data/yifan; T=$1; shift; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/engdefaults/$T; mkdir -p $d/cal; L=$d/recal.log
log() { echo "$(date '+%F %T') $*" >> $L; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) blender $(pgrep -xc blender)"; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
MODEL() { case $1 in l3) echo Meta-Llama-3-8B-Instruct;; q7) echo Qwen2.5-7B-Instruct;; q15) echo Qwen2.5-1.5B-Instruct;; esac; }
for run in "$@"; do tag=${run%?}; k=${run: -1}
  for try in 1 2 3 4 5 6; do
    while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting; $(state)"; sleep 120; done
    sleep 60; pgrep -x blender >/dev/null && continue   # blender often restarts within a minute
    CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$(MODEL $tag) --served-model-name $(MODEL $tag) --port 8702 > $d/cal/server_${tag}$k.log 2>&1 < /dev/null &
    echo $! > $d/pid; up=0
    for i in $(seq 1 200); do curl -sf localhost:8702/v1/models >/dev/null && { up=1; break; }; sleep 3; done
    log "$tag$k up=$up (strict); $(state)"
    rc=1; rm -f $d/busy
    if [ $up = 1 ] && ! pgrep -x blender >/dev/null; then
      python3 -m kvscope twin calibrate http://localhost:8702 --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1 &
      c=$!; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done
      wait $c; rc=$?
      [ -f $d/busy ] && { mv $d/cal/${tag}cal$k.json $d/cal/${tag}cal$k.json.busy 2>/dev/null; mv $d/cal/${tag}cal$k.log $d/cal/${tag}cal$k.log.busy; rc=9; }
    fi
    kill $(cat $d/pid) 2>/dev/null; for i in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
    log "$tag$k exit $rc (strict; 9 = blender seen, redone)"; [ $rc -eq 0 ] && break
  done
done
log "RECAL2-DONE $*"
