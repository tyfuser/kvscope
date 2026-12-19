#!/bin/bash
# Three calibrations per model with the mixed-step measurement (calibration step 6), for the
# backtest in README.md. Blender is checked every 5 s; a calibration that saw it is set aside
# and redone (at most 3 tries). Usage: cal.sh TAG
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/mixstep/$T; mkdir -p $d/cal; L=$d/cal.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
busy() { pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; }
MODEL() { case $1 in l3) echo Meta-Llama-3-8B-Instruct;; q7) echo Qwen2.5-7B-Instruct;; q15) echo Qwen2.5-1.5B-Instruct;; esac; }
for tag in ${MODELS:-q15 q7 l3}; do for k in 1 2 3; do
  for try in 1 2 3; do
    while busy; do log "busy, waiting"; sleep 60; done
    CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$(MODEL $tag) --served-model-name $(MODEL $tag) --port 8702 > $d/cal/server_${tag}$k.log 2>&1 < /dev/null &
    echo $! > $d/pid; sleep 10
    for j in $(seq 1 200); do curl -sf localhost:8702/v1/models >/dev/null && break; sleep 3; done
    rm -f $d/busy; log "$tag$k calibrate try $try"
    python3 -m kvscope twin calibrate http://localhost:8702 --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1 &
    c=$!; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done; wait $c; rc=$?
    kill $(cat $d/pid) 2>/dev/null; for j in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
    if [ -f $d/busy ]; then rc=9; for f in $d/cal/${tag}cal$k.json $d/cal/${tag}cal$k.log; do [ -f $f ] && mv $f ${f}_busy$try; done; fi
    log "$tag$k exit $rc (9 = blender seen, redone)"; [ $rc -eq 0 ] && break
  done
done; done
log "CAL-DONE"
