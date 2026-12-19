#!/bin/bash
# Rerun of l3 R2 unchanged: its server hit CUDA OOM at start-up because the previous server on the
# same GPU had not yet released its memory (server_l3_R2.log). Same job as run_truth.sh, GPU 0 alone.
K=/data/device_bench/yifan_stage_profile_20261209/kvscope; cd $K
export PYTHONPATH=$K/src PATH=$K/vllm-env/bin:$PATH; d=$K/rtx5090
eval "$(sed -n '/^job()/,/^  done; }/p' $d/run_truth.sh)"
mv $d/runs/server_l3_R2.log $d/runs/server_l3_R2_oom.log; mv $d/runs/run_l3_R2.log $d/runs/run_l3_R2_oom.log
echo "redo start $(date +%T)"
job 0 Meta-Llama-3-8B-Instruct l3 R2
echo REDO-DONE $(date +%T)
