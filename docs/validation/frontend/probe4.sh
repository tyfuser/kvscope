#!/bin/bash
# Decode steps with and without arrivals mixed in (mixrate.py), GPU sampled by sampler2.py.
# Usage: probe4.sh TAG
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/frontend/$T; mkdir -p $d; L=$d/probe4.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting"; sleep 60; done
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Qwen2.5-1.5B-Instruct --served-model-name Qwen2.5-1.5B-Instruct --port 8701 > $d/server4.log 2>&1 < /dev/null &
echo $! > $d/pid
sleep 10; for j in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && break; sleep 3; done
log "server up"
python3 $D/frontend/sampler2.py 8701 $d/sampler4.log & S=$!
python3 $D/frontend/mixrate.py http://localhost:8701 $d/mixrate.json > $d/mixrate.log 2>&1; log "mixrate rc $?"
kill $S; kill $(cat $d/pid); for j in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
log "PROBE4-DONE"
