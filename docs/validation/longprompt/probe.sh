#!/bin/bash
# Qwen2.5-7B on the RTX 5880: E4-like load (2079-token prompts, 160 outputs) at several rates,
# every token's arrival time recorded (stream.py), plus engine steps per second (sampler.py).
# Blender is checked every 5 s; a run that saw it is marked _busy.
D=/data/yifan; cd $D; export PATH=$D/vllm-env/bin:$PATH
d=$D/longprompt; mkdir -p $d; L=$d/probe.log
log() { echo "$(date '+%F %T') $*" >> $L; }
pgrep -x blender >/dev/null && { log "blender running; not starting"; exit 1; }
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Qwen2.5-7B-Instruct --served-model-name q7 --port 8703 > $d/server.log 2>&1 < /dev/null &
echo $! > $d/pid
for i in $(seq 1 200); do curl -sf localhost:8703/v1/models >/dev/null && break; sleep 3; done
log "server up"
python3 $d/stream.py 8703 q7 0.5 30 2079 160 $d/warm.jsonl
for r in ${RATES:-0.72 1.44 1.86}; do
  python3 $D/frontend/sampler.py 8703 $d/sampler_$r.log & sp=$!
  python3 $d/stream.py 8703 q7 $r ${SECS:-150} 2079 160 $d/run_$r.jsonl $RANDOM$RANDOM & c=$!
  b=""; while kill -0 $c 2>/dev/null; do pgrep -x blender >/dev/null && b=_busy; sleep 5; done
  kill $sp; [ -n "$b" ] && mv $d/run_$r.jsonl $d/run_${r}_busy.jsonl
  log "rate $r done $b"; sleep 10
done
kill $(cat $d/pid); log "PROBE-DONE"
