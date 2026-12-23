#!/bin/bash
# RTX 5090 phase 2: measured capacities (seed 1) for the committed plans, one fresh server per
# scenario, on the GPUs given (default 0 1 2 3 6 7). Load average and GPU use logged per job.
K=/data/device_bench/yifan_stage_profile_20261209/kvscope; cd $K
export PYTHONPATH=$K/src PATH=$K/vllm-env/bin:$PATH; d=$K/rtx5090; mkdir -p $d/runs
G=(${@:-0 1 2 3 6 7})
job() { gpu=$1; model=$2; tag=$3; keys=$4; port=$((8800 + gpu))
  for key in ${keys//,/ }; do
    CUDA_VISIBLE_DEVICES=$gpu setsid nohup vllm serve $K/models/$model --served-model-name $model --port $port \
      > $d/runs/server_${tag}_$key.log 2>&1 < /dev/null & pid=$!
    for i in $(seq 1 200); do curl -sf localhost:$port/v1/models >/dev/null && break; sleep 3; done
    echo "$(date +%T) $tag $key start load $(cut -d' ' -f1-3 /proc/loadavg) gpus $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ,)" >> $d/runs/load.log
    python3 -m kvscope validate run $d/plan_$tag.json http://localhost:$port --out-dir $d/runs/$tag --only $key \
      --seeds 1 --client-procs 4 > $d/runs/run_${tag}_$key.log 2>&1
    echo "$(date +%T) $tag $key done load $(cut -d' ' -f1-3 /proc/loadavg)" | tee -a $d/runs/load.log
    kill $pid; for i in $(seq 1 30); do curl -sf localhost:$port/v1/models >/dev/null || break; sleep 2; done; sleep 5
  done; }
L=Meta-Llama-3-8B-Instruct; Q7=Qwen2.5-7B-Instruct; Q15=Qwen2.5-1.5B-Instruct
mkdir -p $d/runs/l3 $d/runs/q7 $d/runs/q15
echo "start $(date +%T)"
job ${G[0]} $L l3 R1,R2,R3 &
job ${G[1]} $L l3 R4,R5,R6 &
(job ${G[2]} $L l3 R7,R8; job ${G[2]} $Q15 q15 R1) &
job ${G[3]} $Q7 q7 R2,R4 &
job ${G[4]} $Q7 q7 R6,R8 &
job ${G[5]} $Q15 q15 R3,R5,R7 &
wait; echo TRUTH-DONE $(date +%T)
