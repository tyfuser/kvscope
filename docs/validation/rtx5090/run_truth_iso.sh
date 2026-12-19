#!/bin/bash
# Post-hoc diagnostic, NOT part of the pre-registered score: re-measure the two largest over-predictions
# (q7 R4, q15 R7) one at a time on an otherwise idle machine, to see whether the +10% Qwen bias came
# from the 6 concurrent lanes of run_truth.sh (load average rose from 4 to 36). Waits for the redos.
K=/data/device_bench/yifan_stage_profile_20261209/kvscope; cd $K
export PYTHONPATH=$K/src PATH=$K/vllm-env/bin:$PATH; d=$K/rtx5090
until grep -q REDO-DONE $d/run_truth_redo.log && grep -q REDO2-DONE $d/run_truth_redo2.log; do sleep 20; done
eval "$(sed -n '/^job()/,/^  done; }/p' $d/run_truth.sh | sed 's#\$d/runs#$d/runs_iso#g; s#--out-dir \$d/runs_iso/\$tag#--out-dir $d/runs_iso/$tag#')"
mkdir -p $d/runs_iso/q7 $d/runs_iso/q15
echo "iso start $(date +%T)"
job 0 Qwen2.5-7B-Instruct q7 R4
job 0 Qwen2.5-1.5B-Instruct q15 R7
echo ISO-DONE $(date +%T)
