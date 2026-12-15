#!/bin/bash
# TP phase 1 (fit): Llama-3-8B at TP=2 on GPUs 0,1: three calibrations, then a profile.
# Qwen2.5-7B at TP=1 on GPU 2: three fresh calibrations (the source of the held-out TP=2 prediction).
cd ~/kvscope-tune; export PYTHONPATH=srctp; d=$PWD/tp; mkdir -p $d/traces; chmod 777 $d/traces
serve() { c=$1; gpus=$2; port=$3; model=$4; shift 4
  docker rm -f $c >/dev/null 2>&1
  docker run -d --name $c --gpus "\"device=$gpus\"" --network host --ipc host -v ~/models:/models:ro -v $d/traces:/traces \
    vllm/vllm-openai:v0.32.0 --model /models/$model --served-model-name $model --port $port "$@" >/dev/null
  for i in $(seq 1 300); do curl -sf localhost:$port/v1/models >/dev/null && return 0; sleep 3; done; return 1; }
llama() { L=Meta-Llama-3-8B-Instruct
  for k in 1 2 3; do
    serve kvs-tp2 0,1 8401 $L --tensor-parallel-size 2 || echo "llama tp2 failed to start"
    python3 -m kvscope twin calibrate http://localhost:8401 --out $d/l3tp2cal$k.json > $d/l3tp2cal$k.log 2>&1
  done
  docker logs kvs-tp2 > $d/l3tp2_server.log 2>&1
  serve kvs-tp2 0,1 8401 $L --tensor-parallel-size 2 \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/traces", "torch_profiler_with_stack": false, "ignore_frontend": true}'
  python3 -m kvscope profile http://localhost:8401 --trace-dir $d/traces --batch 1,8,32,128 --out $d/l3tp2_profile.json \
    > $d/l3tp2_profile.txt 2> $d/l3tp2_profile.err
  docker rm -f kvs-tp2 >/dev/null; echo "llama done $(date +%T)"; }
qwen() { Q=Qwen2.5-7B-Instruct
  for k in 1 2 3; do
    serve kvs-q7 2 8402 $Q
    python3 -m kvscope twin calibrate http://localhost:8402 --out $d/q7cal$k.json > $d/q7cal$k.log 2>&1
  done
  docker rm -f kvs-q7 >/dev/null; echo "qwen done $(date +%T)"; }
echo "start $(date +%T)"; llama & qwen & wait; echo TPFIT-DONE $(date +%T)
