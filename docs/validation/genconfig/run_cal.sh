#!/bin/bash
# Phase 1 on the A800: three calibrations of Qwen2.5-7B per arm, each on a fresh server.
# Arm a: default flags (the model's generation_config sets repetition_penalty 1.05, top_k 20,
# top_p 0.8, temperature 0.7 as request defaults). Arm b: --generation-config vllm (none).
cd ~/kvscope-tune; export PYTHONPATH=srcgc; d=genconfig; mkdir -p $d/cal
Q=Qwen2.5-7B-Instruct
cal() { gpu=$1; arm=$2; port=$3; shift 3; c=kvs-gc$port
  for k in 1 2 3; do
    docker rm -f $c >/dev/null 2>&1
    docker run -d --name $c --gpus "\"device=$gpu\"" --network host --ipc host -v ~/models:/models:ro \
      vllm/vllm-openai:v0.32.0 --model /models/$Q --served-model-name $Q --port $port "$@" >/dev/null
    for i in $(seq 1 300); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
    echo "$(date +%T) $arm$k load $(cut -d' ' -f1-3 /proc/loadavg)" >> $d/cal/load.log
    python3 -m kvscope twin calibrate http://localhost:$port --out $d/cal/${arm}cal$k.json > $d/cal/${arm}cal$k.log 2>&1
    echo "$(date +%T) $arm$k exit $?"; docker logs $c > $d/cal/server_${arm}$k.log 2>&1; docker rm -f $c >/dev/null
  done; }
echo "start $(date +%T)"
cal 0 a 8611 &
cal 1 b 8612 --generation-config vllm &
wait; echo CAL-DONE $(date +%T)
