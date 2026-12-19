#!/bin/bash
# Qwen2.5-1.5B at fixed rates around its collapse (engconfirm2 D1 on the PRO 5000: passes at
# 19.65 req/s, collapses at 20.36), with 4 and with 8 load-generator processes, while sampler.py
# logs per-process CPU and the engine's step rate. Locates the bottleneck: the client, the API
# server or the engine core. Usage: probe.sh TAG
D=/data/yifan; T=$1; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/frontend/$T; mkdir -p $d; L=$d/probe.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
while pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; do log "busy, waiting"; sleep 60; done
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Qwen2.5-1.5B-Instruct --served-model-name Qwen2.5-1.5B-Instruct --port 8701 > $d/server.log 2>&1 < /dev/null &
echo $! > $d/pid
for j in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && break; sleep 3; done
log "server up; nproc $(nproc); $(lscpu | grep -E '^Model name|^Thread|^Core' | tr -s ' ' | tr '\n' ';')"
python3 $D/frontend/sampler.py 8701 $d/sampler.log & S=$!
for procs in 4 8; do
  log "procs $procs start"
  python3 -m kvscope tune http://localhost:8701 --input-len 256 --output-len 640 --dist lognormal \
    --slo-ttft 0.8 --slo-tpot 0.035 --rates ${RATES:-14,19,20.5,22} --duration 60 --client-procs $procs \
    --out $d/tune_p$procs.json --no-color > $d/tune_p$procs.log 2>&1
  log "procs $procs done rc $? blender $(pgrep -xc blender)"
done
kill $S; kill $(cat $d/pid); for j in $(seq 1 90); do [ "$(gpu_mem)" -lt 1000 ] && break; sleep 2; done
log "PROBE-DONE"
