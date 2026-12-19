#!/bin/bash
# Engine-side ctx_mixed probe on Llama-3-8B: batch 64/128 decoding beside a 1024-token prefill,
# background contexts ~256 vs ~3072. Waits for an idle host; redone if blender shows up.
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/engdefaults/$T; L=$d/ctxprobe.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
for try in 1 2 3 4 5 6 7 8; do
  while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do sleep 120; done
  sleep 60; pgrep -x blender >/dev/null && continue
  CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Meta-Llama-3-8B-Instruct --served-model-name Meta-Llama-3-8B-Instruct --port 8702 > $d/server_ctxprobe.log 2>&1 < /dev/null &
  echo $! > $d/pid
  for i in $(seq 1 200); do curl -sf localhost:8702/v1/models >/dev/null && break; sleep 3; done
  rm -f $d/busy; log "start try $try; blender $(pgrep -xc blender)"
  python3 engdefaults/ctxprobe.py Meta-Llama-3-8B-Instruct $d/ctxprobe_l3.json > $d/ctxprobe_l3.out 2>&1 &
  c=$!; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done
  kill $(cat $d/pid); for i in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
  if [ -f $d/busy ]; then log "blender seen, redo"; mv $d/ctxprobe_l3.out $d/ctxprobe_l3.out.busy; else log "CTXPROBE-DONE"; break; fi
done
