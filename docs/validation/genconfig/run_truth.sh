#!/bin/bash
# Phase 2 on the A800: measured capacities, 1 seed, one fresh server per scenario, each arm's
# server started as in its calibrations. Two GPUs per arm.
cd ~/kvscope-tune; export PYTHONPATH=srcgc; d=genconfig
Q=Qwen2.5-7B-Instruct
job() { gpu=$1; arm=$2; keys=$3; port=$4; shift 4; c=kvs-gt$port; mkdir -p $d/runs_$arm
  for key in ${keys//,/ }; do
    docker rm -f $c >/dev/null 2>&1
    docker run -d --name $c --gpus "\"device=$gpu\"" --network host --ipc host -v ~/models:/models:ro \
      vllm/vllm-openai:v0.32.0 --model /models/$Q --served-model-name $Q --port $port "$@" >/dev/null
    up=no; for i in $(seq 1 300); do curl -sf localhost:$port/v1/models >/dev/null && up=yes && break; sleep 3; done
    echo "$(date +%T) $arm $key up=$up load $(cut -d' ' -f1-3 /proc/loadavg)" >> $d/runs_load.log
    python3 -m kvscope validate run $d/plan_$arm.json http://localhost:$port --out-dir $d/runs_$arm --only $key \
      --seeds 1 --client-procs 4 > $d/runs_$arm/run_$key.log 2>&1
    echo "$(date +%T) $arm $key done"; docker logs $c > $d/runs_$arm/server_$key.log 2>&1; docker rm -f $c >/dev/null
  done; }
echo "start $(date +%T)"
job 0 a R1,R3,R5,R7 8621 &
job 1 a R2,R4,R6,R8 8622 &
job 2 b R1,R3,R5,R7 8623 --generation-config vllm &
job 3 b R2,R4,R6,R8 8624 --generation-config vllm &
wait; echo TRUTH-DONE $(date +%T)
