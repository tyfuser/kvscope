#!/bin/bash
# Three fresh Llama-3-8B calibrations with the changed `twin calibrate` (README section 3).
cd ~/kvscope-tune; export PYTHONPATH=srcprof
g=1; port=8202; c=kvs-recal; m=Meta-Llama-3-8B-Instruct; d=$PWD/profile/recal; mkdir -p $d
for k in 1 2 3; do
  docker rm -f $c >/dev/null 2>&1
  docker run -d --name $c --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro \
    vllm/vllm-openai:v0.32.0 --model /models/$m --served-model-name $m --port $port >/dev/null
  for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
  python3 -m kvscope twin calibrate http://localhost:$port --out $d/l3cal$k.json > $d/cal$k.log 2>&1
  docker rm -f $c >/dev/null
done
echo RECAL-DONE $(date +%T)
