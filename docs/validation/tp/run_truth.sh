#!/bin/bash
# Phase 2: measured capacities (seed 1) for the committed plans.
#   TP=2: Llama-3-8B (plan_l3tp2.json) and Qwen2.5-7B (plan_q7tp2.json), R2/R4/R6/R8, four 2-GPU servers.
#   Prefix: Llama-3-8B TP=1 (../prefix/plan.json), P1-P4, one GPU each.
cd ~/kvscope-tune; export PYTHONPATH=srctp
job() { gpus=$1; model=$2; plan=$3; keys=$4; out=$5; port=$6; shift 6; c=kvs-t$port
  for key in ${keys//,/ }; do
    docker rm -f $c >/dev/null 2>&1
    docker run -d --name $c --gpus "\"device=$gpus\"" --network host --ipc host -v ~/models:/models:ro \
      vllm/vllm-openai:v0.32.0 --model /models/$model --served-model-name $model --port $port "$@" >/dev/null
    for i in $(seq 1 300); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
    python3 -m kvscope validate run $plan http://localhost:$port --out-dir $out --only $key --seeds 1 --client-procs 4 \
      > $out/run_$key.log 2>&1
    echo "$(date +%T) $model $key done"; docker rm -f $c >/dev/null
  done; }
L=Meta-Llama-3-8B-Instruct; Q=Qwen2.5-7B-Instruct
mkdir -p tp/runs_l3 tp/runs_q7 prefix/runs
echo "start $(date +%T)"
job 0,1 $L tp/plan_l3tp2.json R2,R4 tp/runs_l3 8501 --tensor-parallel-size 2 &
job 2,3 $L tp/plan_l3tp2.json R6,R8 tp/runs_l3 8502 --tensor-parallel-size 2 &
job 4,5 $Q tp/plan_q7tp2.json R2,R4 tp/runs_q7 8503 --tensor-parallel-size 2 &
job 6,7 $Q tp/plan_q7tp2.json R6,R8 tp/runs_q7 8504 --tensor-parallel-size 2 &
wait
job 0 $L prefix/plan.json P1 prefix/runs 8511 & job 1 $L prefix/plan.json P2 prefix/runs 8512 &
job 2 $L prefix/plan.json P3 prefix/runs 8513 & job 3 $L prefix/plan.json P4 prefix/runs 8514 &
wait
echo TRUTH-DONE $(date +%T)
