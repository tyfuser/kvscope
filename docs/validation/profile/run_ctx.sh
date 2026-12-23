#!/bin/bash
# Context-cost slope: Llama-3-8B, batch 32 and 128, mean context 256 vs 2176 (see README section 2).
cd ~/kvscope-tune; export PYTHONPATH=srcprof
g=1; port=8202; c=kvs-ctx; m=Meta-Llama-3-8B-Instruct; d=$PWD/profile/ctx; mkdir -p $d/traces; chmod 777 $d/traces
docker rm -f $c >/dev/null 2>&1
docker run -d --name $c --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro -v $d/traces:/traces \
  vllm/vllm-openai:v0.32.0 --model /models/$m --served-model-name $m --port $port \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/traces", "torch_profiler_with_stack": false, "ignore_frontend": true}' >/dev/null
for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
for L in 128 2048; do
  python3 -m kvscope profile http://localhost:$port --trace-dir $d/traces --batch 32,128 --input-len $L \
    --twin rematch/l3cal1.json --out $d/ctx$L.json > $d/ctx$L.txt 2> $d/ctx$L.err
done
docker logs $c > $d/server.log 2>&1; docker rm -f $c >/dev/null
echo CTX-DONE $(date +%T)
