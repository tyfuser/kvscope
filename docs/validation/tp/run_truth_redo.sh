#!/bin/bash
# Re-run the three TP=2 truths whose server never came up in run_truth.sh (connection refused).
cd ~/kvscope-tune; export PYTHONPATH=srctp
job() { gpus=$1; model=$2; plan=$3; keys=$4; out=$5; port=$6; shift 6; c=kvs-r$port
  for key in ${keys//,/ }; do
    docker rm -f $c >/dev/null 2>&1
    docker run -d --name $c --gpus "\"device=$gpus\"" --network host --ipc host -v ~/models:/models:ro \
      vllm/vllm-openai:v0.32.0 --model /models/$model --served-model-name $model --port $port "$@" >/dev/null
    up=no; for i in $(seq 1 300); do curl -sf localhost:$port/v1/models >/dev/null && up=yes && break; sleep 3; done
    docker logs $c > $out/server_$key.log 2>&1
    echo "$(date +%T) $model $key server up=$up"
    python3 -m kvscope validate run $plan http://localhost:$port --out-dir $out --only $key --seeds 1 --client-procs 4 \
      > $out/run_$key.log 2>&1
    echo "$(date +%T) $model $key done"; docker rm -f $c >/dev/null
  done; }
L=Meta-Llama-3-8B-Instruct; Q=Qwen2.5-7B-Instruct
echo "start $(date +%T)"
job 4,5 $Q tp/plan_q7tp2.json R2 tp/runs_q7 8523 --tensor-parallel-size 2 &
job 6,7 $L tp/plan_l3tp2.json R2,R6 tp/runs_l3 8524 --tensor-parallel-size 2 &
wait; echo REDO-DONE $(date +%T)
