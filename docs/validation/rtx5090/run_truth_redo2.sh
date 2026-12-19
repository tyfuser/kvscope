#!/bin/bash
# Rerun of q15 R1 unchanged: its server stalled (7 of 8 probe requests timed out at concurrency 1 while
# the engine sat idle; server_q15_R1_stall.log), so it measured 0. Same job as run_truth.sh, GPU 1 alone.
K=/data/device_bench/yifan_stage_profile_20261209/kvscope; cd $K
export PYTHONPATH=$K/src PATH=$K/vllm-env/bin:$PATH; d=$K/rtx5090
eval "$(sed -n '/^job()/,/^  done; }/p' $d/run_truth.sh)"
mv $d/runs/server_q15_R1.log $d/runs/server_q15_R1_stall.log; mv $d/runs/run_q15_R1.log $d/runs/run_q15_R1_stall.log
mv $d/runs/q15/R1_s1.json $d/runs/q15_R1_s1_stall.json
echo "redo2 start $(date +%T)"
job 1 Qwen2.5-1.5B-Instruct q15 R1
echo REDO2-DONE $(date +%T)
