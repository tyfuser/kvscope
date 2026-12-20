#!/bin/bash
# Same server session: kvscope's own truth run for E4 and E2 (as engconfirm3 night.sh ran them,
# plan A of 5880), then stream.py at 1.44 and 1.68 req/s (E4 lengths). Blender checked every 5 s.
D=/data/yifan; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
d=$D/longprompt/p2; mkdir -p $d; L=$d/probe.log
log() { echo "$(date '+%F %T') $*" >> $L; }
pgrep -x blender >/dev/null && { log "blender running; not starting"; exit 1; }
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/Qwen2.5-7B-Instruct --served-model-name Qwen2.5-7B-Instruct --port 8700 > $d/server.log 2>&1 < /dev/null &
echo $! > $d/pid
for i in $(seq 1 200); do curl -sf localhost:8700/v1/models >/dev/null && break; sleep 3; done
log "server up"
b() { pgrep -x blender >/dev/null && echo 1 > $d/busy; }
for k in E4 E2; do
  python3 -m kvscope validate run $D/engconfirm3/5880/plan_A_q7.json http://localhost:8700 --out-dir $d --only $k \
    --seeds 1 --client-procs 4 > $d/run_$k.log 2>&1 & c=$!
  while kill -0 $c 2>/dev/null; do b; sleep 5; done; log "$k done $(cat $d/busy 2>/dev/null)"
done
for r in 1.44 1.68; do
  python3 $D/longprompt/stream.py 8700 Qwen2.5-7B-Instruct $r 150 2079 160 $d/stream_$r.jsonl $RANDOM$RANDOM & c=$!
  while kill -0 $c 2>/dev/null; do b; sleep 5; done; log "stream $r done $(cat $d/busy 2>/dev/null)"; sleep 10
done
kill $(cat $d/pid); log "PROBE-DONE"
