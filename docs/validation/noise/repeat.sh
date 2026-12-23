#!/bin/bash
# Repeat one validation truth N times on the 5880, same plan, fresh server each time, to see how
# much the measured capacity moves run to run. Blender is checked every 5 s; a run that saw it is
# marked busy. Usage: repeat.sh TAG MODEL_TAG KEY N
D=/data/yifan; T=$1; M=$2; K=$3; N=$4; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/noise/$T; mkdir -p $d; L=$d/repeat.log; P=$D/engconfirm2/$T/plan_A_$M.json
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
MODEL() { case $1 in l3) echo Meta-Llama-3-8B-Instruct;; q7) echo Qwen2.5-7B-Instruct;; q15) echo Qwen2.5-1.5B-Instruct;; esac; }
for i in $(seq 1 $N); do
  while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting"; sleep 60; done
  CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$(MODEL $M) --served-model-name $(MODEL $M) --port 8700 > $d/server_$M_$K_$i.log 2>&1 < /dev/null &
  echo $! > $d/pid
  for j in $(seq 1 200); do curl -sf localhost:8700/v1/models >/dev/null && break; sleep 3; done
  rm -f $d/busy; log "$M $K rep $i start"
  python3 -m kvscope validate run $P http://localhost:8700 --out-dir $d/${M}_${K}_$i --only $K --seeds 1 --client-procs 4 > $d/run_${M}_${K}_$i.log 2>&1 &
  c=$!; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done; wait $c; rc=$?
  kill $(cat $d/pid) 2>/dev/null; for j in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
  log "$M $K rep $i done rc $rc busy $([ -f $d/busy ] && echo yes || echo no)"
done
log "REPEAT-DONE"
