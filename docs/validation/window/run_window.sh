#!/bin/bash
# tune with and without --confirm-requests 150, 4 seeds, on a KV-bound and a compute-bound scenario.
cd ~/kvscope-tune; export PYTHONPATH=srcwin; mkdir -p window/runs
M=Qwen2.5-1.5B-Instruct
run() { g=$1; sc=$2; arm=$3; seed=$4; port=$((8780+g)); c=kvs-w$g
  if [ $sc = W1 ]; then extra="--num-gpu-blocks-override 1024 --max-model-len 8192"
    wl="--input-len 1024 --output-len 1024 --dist lognormal --slo-ttft 2 --slo-tpot 0.06"
  else extra=""; wl="--input-len 1024 --output-len 256 --dist lognormal --slo-ttft 1 --slo-tpot 0.04"; fi
  if [ $arm = c150 ]; then cr="--confirm-requests 150"; else cr=""; fi
  docker rm -f $c >/dev/null 2>&1
  docker run -d --name $c --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro \
    vllm/vllm-openai:v0.32.0 --model /models/$M --served-model-name $M --port $port $extra >/dev/null
  for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
  s0=$(date +%s)
  python3 -m kvscope tune http://localhost:$port $wl --seed $seed --client-procs 4 $cr \
    --out window/runs/${sc}_${arm}_s$seed.json > window/runs/${sc}_${arm}_s$seed.log 2>&1
  echo "$(date +%T) $sc $arm s$seed done in $(( $(date +%s) - s0 ))s"; docker rm -f $c >/dev/null; }
echo "start $(date +%T)"
for sc in W1 W2; do
  run 0 $sc base 1 & run 1 $sc c150 1 & run 2 $sc base 2 & run 3 $sc c150 2 &
  run 4 $sc base 3 & run 5 $sc c150 3 & run 6 $sc base 4 & run 7 $sc c150 4 & wait
done
echo WINDOW-DONE $(date +%T)
