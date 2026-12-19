#!/bin/bash
# Calibration drift study: 3 rounds about 2 h apart; per round, one session per GPU (fresh
# container, 3 calibrations, then R8 measured with seeds 1 and 2 on the same container).
cd ~/kvscope-tune; export PYTHONPATH=srcdrift
L=Meta-Llama-3-8B-Instruct
session() { r=$1; g=$2; port=$((8760+g)); c=kvs-dr$g; d=drift/$r/g$g; mkdir -p $d/runs
  docker rm -f $c >/dev/null 2>&1
  docker run -d --name $c --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro \
    vllm/vllm-openai:v0.32.0 --model /models/$L --served-model-name $L --port $port >/dev/null
  for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
  for k in 1 2 3; do python3 -m kvscope twin calibrate http://localhost:$port --out $d/l3cal$k.json > $d/cal$k.log 2>&1; done
  python3 -m kvscope validate run rematch/plan.json http://localhost:$port --out-dir $d/runs --only R8 --client-procs 4 > $d/run.log 2>&1
  echo "$(date +%T) $r gpu$g done"; docker rm -f $c >/dev/null; }
for r in A B C; do
  echo "round $r start $(date +%T)"
  for g in 0 1 2 3 4 5 6 7; do session $r $g & done; wait
  echo "round $r end $(date +%T)"
  [ $r != C ] && sleep 5400
done
echo DRIFT-DONE $(date +%T)
