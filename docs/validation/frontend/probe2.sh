#!/bin/bash
# Part 1: closed-burst decode steps at large batch x long context (bigctx.py). Part 2: one open-loop
# rate past the collapse (28 req/s, D1 shape) with sampler2.py logging GPU utilization and the
# engine core's busiest threads. Usage: probe2.sh TAG
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/frontend/$T; mkdir -p $d; L=$d/probe2.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting"; sleep 60; done
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Qwen2.5-1.5B-Instruct --served-model-name Qwen2.5-1.5B-Instruct --port 8701 > $d/server2.log 2>&1 < /dev/null &
echo $! > $d/pid
sleep 10; for j in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && break; sleep 3; done
log "server up"
python3 $D/frontend/sampler2.py 8701 $d/sampler2.log & S=$!
python3 $D/frontend/bigctx.py http://localhost:8701 $d/bigctx.json > $d/bigctx.log 2>&1; log "bigctx rc $?"
python3 -m kvscope tune http://localhost:8701 --input-len 256 --output-len 640 --dist lognormal \
  --slo-ttft 0.8 --slo-tpot 0.035 --rates 28 --duration 60 --client-procs 4 --out $d/tune_28.json --no-color > $d/tune_28.log 2>&1
log "tune rc $? blender $(pgrep -xc blender)"
kill $S; kill $(cat $d/pid); for j in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
log "PROBE2-DONE"
