#!/bin/bash
# RTX 5090 phase 1: three calibrations per model, each on a freshly started server.
# vLLM 0.32.0 + torch 2.13.0 (cu130) from PyPI in vllm-env (the A800 used the docker image of
# the same versions). Usage: run_cal.sh GPU_LLAMA GPU_Q7 GPU_Q15
K=/data/device_bench/yifan_stage_profile_20261209/kvscope; cd $K
export PYTHONPATH=$K/src PATH=$K/vllm-env/bin:$PATH; d=$K/rtx5090; mkdir -p $d/cal
serve() { gpu=$1; port=$2; model=$3; log=$4
  CUDA_VISIBLE_DEVICES=$gpu setsid nohup $K/vllm-env/bin/vllm serve $K/models/$model --served-model-name $model \
    --port $port > $log 2>&1 < /dev/null &
  echo $! > $d/cal/pid_$port
  for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && return 0; sleep 3; done; return 1; }
stop() { kill $(cat $d/cal/pid_$1) 2>/dev/null; for i in $(seq 1 30); do curl -sf localhost:$1/v1/models >/dev/null || break; sleep 2; done; sleep 5; }
cal() { gpu=$1; port=$2; model=$3; tag=$4
  for k in 1 2 3; do
    serve $gpu $port $model $d/cal/server_${tag}$k.log || echo "$tag$k: server did not start"
    echo "$(date +%T) $tag$k load $(cut -d' ' -f1-3 /proc/loadavg) gpus $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ,)" >> $d/cal/load.log
    python3 -m kvscope twin calibrate http://localhost:$port --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1
    echo "$(date +%T) $tag$k exit $?"; stop $port
  done; }
echo "start $(date +%T)"
cal $1 8701 Meta-Llama-3-8B-Instruct l3 &
cal $2 8702 Qwen2.5-7B-Instruct q7 &
cal $3 8703 Qwen2.5-1.5B-Instruct q15 &
wait; echo CAL-DONE $(date +%T)
