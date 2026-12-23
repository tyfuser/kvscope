#!/bin/bash
# kvscope ab / tune --baseline check on the RTX PRO 5000 (README). Starts after engconfirm5 has
# finished on this host and the GPU has been idle for 10 minutes. Eight `kvscope ab` runs, in
# this order; a run that saw blender is kept as _busyN and redone (at most 2 tries).
D=/data/yifan; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/abcheck; mkdir -p $d; L=$d/run.log
log() { echo "$(date '+%F %T') $*" >> $L; }
gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
busy() { pgrep -x blender >/dev/null || [ "$(gpu_mem)" -gt 1000 ]; }
log "armed"
until grep -q "NIGHT-DONE\|ABORT\|INCOMPLETE" $D/engconfirm5/pro5000/night.log 2>/dev/null; do sleep 120; done
quiet=0; while [ $quiet -lt 10 ]; do if busy; then quiet=0; else quiet=$((quiet + 1)); fi; sleep 60; done
log "idle, starting"
M=$D/models/Qwen2.5-7B-Instruct
BASE="vllm serve $M --served-model-name q7"
W="--slo-ttft 1 --slo-tpot 0.04 --input-len 1024 --output-len 256 --dist lognormal --repeats 2 --client-procs 4"
i=0
for job in "AA1 $BASE" "BIG1 $BASE --max-num-seqs 24" "AA2 $BASE" "SMALL1 $BASE --max-num-seqs 48" \
           "AA3 $BASE" "BIG2 $BASE --max-num-seqs 24" "AA4 $BASE" "SMALL2 $BASE --max-num-seqs 48"; do
  key=${job%% *}; cmdb=${job#* }; i=$((i + 1))
  for try in 1 2; do
    rm -f $d/busy
    log "$key start (seed $((i * 10))); B = $cmdb"
    CUDA_VISIBLE_DEVICES=0 python3 -m kvscope ab --a "$BASE" --b "$cmdb" $W --seed $((i * 10)) \
      --log-dir $d/logs_$key --out $d/$key.json > $d/$key.log 2>&1 & c=$!
    while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && echo 1 > $d/busy; sleep 5; done
    wait $c; rc=$?
    log "$key done rc $rc busy $([ -f $d/busy ] && echo 1 || echo 0): $(grep -E 'IS BETTER|IS WORSE|NO CLEAR' $d/$key.log | head -1)"
    [ -f $d/busy ] || break
    mv $d/$key.json $d/${key}_busy$try.json 2>/dev/null; mv $d/$key.log $d/${key}_busy$try.log
  done
done
log "ABCHECK-DONE"
