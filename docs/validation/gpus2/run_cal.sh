#!/bin/bash
# Stage 2: three calibrations per model on this host's one GPU, each on a freshly started
# server, models one after another. Usage: run_cal.sh TAG (pro5000 or 5880). Load logged.
D=/data/yifan; cd $D; T=$1
export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH; d=$D/gpus2/$T; mkdir -p $d/cal
serve() { CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$1 --served-model-name $1 --port 8700 \
    > $2 2>&1 < /dev/null & echo $! > $d/cal/pid
  for i in $(seq 1 200); do curl -sf localhost:8700/v1/models >/dev/null && return 0; sleep 3; done; return 1; }
stop() { kill $(cat $d/cal/pid) 2>/dev/null
  for i in $(seq 1 30); do curl -sf localhost:8700/v1/models >/dev/null || break; sleep 2; done
  for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1000 ] && break; sleep 2; done; }
echo "start $(date +%T)"
for pair in l3:Meta-Llama-3-8B-Instruct q7:Qwen2.5-7B-Instruct q15:Qwen2.5-1.5B-Instruct; do
  tag=${pair%%:*}; model=${pair#*:}
  for k in 1 2 3; do
    serve $model $d/cal/server_${tag}$k.log || echo "$tag$k: server did not start"
    echo "$(date +%T) $tag$k load $(cut -d' ' -f1-3 /proc/loadavg) gpu $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')" >> $d/cal/load.log
    python3 -m kvscope twin calibrate http://localhost:8700 --out $d/cal/${tag}cal$k.json > $d/cal/${tag}cal$k.log 2>&1
    echo "$(date +%T) $tag$k exit $?"; stop
  done
done
echo CAL-DONE $(date +%T)
