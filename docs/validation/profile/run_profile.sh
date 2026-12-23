#!/bin/bash
# kvscope profile on real vLLM 0.32: Qwen2.5-0.5B (GPU 0) and Llama-3-8B (GPU 1), each with the
# torch profiler on and its trace directory mounted, decode at batch 1, 8, 32, 128.
cd ~/kvscope-tune; export PYTHONPATH=srcprof
run() { g=$1; m=$2; tag=$3; port=$((8201+g)); c=kvs-pf$g; d=$PWD/profile/$tag; mkdir -p $d/traces; chmod 777 $d/traces
  docker rm -f $c >/dev/null 2>&1
  docker run -d --name $c --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro -v $d/traces:/traces \
    vllm/vllm-openai:v0.32.0 --model /models/$m --served-model-name $m --port $port \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/traces", "torch_profiler_with_stack": false, "ignore_frontend": true}' >/dev/null
  for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
  python3 -m kvscope profile http://localhost:$port --trace-dir $d/traces --batch 1,8,32,128 --out $d/profile.json > $d/profile.txt 2> $d/profile.err
  docker rm -f $c >/dev/null; echo "$tag done $(date +%T)"; }
run 0 Qwen2.5-0.5B-Instruct q05b &
run 1 Meta-Llama-3-8B-Instruct l3 &
wait
echo PROFILE-DONE $(date +%T)
