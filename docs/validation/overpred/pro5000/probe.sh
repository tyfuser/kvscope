#!/bin/bash
# Why the RTX 5880 over-predicts short-prompt scenarios (engconfirm4 F7, 176 in / 160 out):
# open-loop load at three rates around the knee, every token's arrival recorded (stream.py),
# plus per-process CPU and engine steps (sampler.py). Same server flags as the truth runs.
# Usage: probe.sh TAG "L3_RATES" "Q15_RATES"; blender checked every 5 s, a run that saw it is _busy.
D=/data/yifan; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$PATH
d=$D/overpred; mkdir -p $d; L=$d/probe.log
log() { echo "$(date '+%F %T') $*" >> $L; }
pgrep -x blender >/dev/null && { log "blender running; not starting"; exit 1; }
for job in "Meta-Llama-3-8B-Instruct l3 $2" "Qwen2.5-1.5B-Instruct q15 $3"; do
  set -- $job; M=$1; t=$2; shift 2
  CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$M --served-model-name $M --port 8710 > $d/server_$t.log 2>&1 < /dev/null &
  echo $! > $d/pid
  for i in $(seq 1 200); do curl -sf localhost:8710/v1/models >/dev/null && break; sleep 3; done
  log "$t server up"
  python3 $D/longprompt/stream.py 8710 $M 2 20 176 160 $d/warm_$t.jsonl
  for r in "$@"; do
    python3 $D/frontend/sampler.py 8710 $d/sampler_${t}_$r.log & sp=$!
    python3 $D/longprompt/stream.py 8710 $M $r 120 176 160 $d/run_${t}_$r.jsonl $RANDOM & c=$!
    b=""; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && b=_busy; sleep 5; done
    kill $sp; [ -n "$b" ] && mv $d/run_${t}_$r.jsonl $d/run_${t}_${r}_busy.jsonl
    log "$t rate $r done $b"; sleep 10
  done
  kill $(cat $d/pid); sleep 20
done
log "PROBE-DONE"
