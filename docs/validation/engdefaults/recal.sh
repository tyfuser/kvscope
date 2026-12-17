#!/bin/bash
# Three calibrations per model with the current code, on target TAG, into /data/yifan/engdefaults/TAG/cal.
# Starts only on an idle host (no blender, GPU free); each server start waits for blender to be gone.
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/engdefaults/$T; mkdir -p $d/cal; L=$d/recal.log
log() { echo "$(date '+%F %T') $*" >> $L; }
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) blender $(pgrep -xc blender)"; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
MODEL() { case $1 in l3) echo Meta-Llama-3-8B-Instruct;; q7) echo Qwen2.5-7B-Instruct;; q15) echo Qwen2.5-1.5B-Instruct;; esac; }
for tag in l3 q7 q15; do for k in 1 2 3; do
  for try in 1 2; do
    while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting; $(state)"; sleep 120; done
    CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$(MODEL $tag) --served-model-name $(MODEL $tag) --port 8702 > $d/cal/server_${tag}$k.log 2>&1 < /dev/null &
    echo $! > $d/pid; up=0
    for i in $(seq 1 200); do curl -sf localhost:8702/v1/models >/dev/null && { up=1; break; }; sleep 3; done
    log "$tag$k up=$up; $(state)"
    rc=1; [ $up = 1 ] && { python3 -m kvscope twin calibrate http://localhost:8702 --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1; rc=$?; }
    kill $(cat $d/pid) 2>/dev/null; for i in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
    log "$tag$k exit $rc"; [ $rc -eq 0 ] && break
  done
done; done
log "RECAL-DONE"
