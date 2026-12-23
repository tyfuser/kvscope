#!/bin/bash
# One cell: cell.sh MODEL_DIR SHORT N KERNEL THETA TAG WARM WINDOW   (KERNEL stock|split, THETA "" = mixed)
D=/data/yifan; W=$D/ebkernel; cd $W; E=$D/vllm-env; O=$D/mixtax/overlay
export PATH=$E/bin:$PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 EB_THETA="$5" EB_COUNTS=$W/counts.json
log() { echo "$(date '+%F %T') $*" >> run.log; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
clean() { ! pgrep -x blender >/dev/null; }
grep -q "\"tag\": \"$6\"" $2.jsonl 2>/dev/null && exit 0
clean && [ "$(mem)" -lt 1000 ] || { log "$6 busy, not run"; exit 1; }
rm -f counts.json; pp=$W; [ $4 = split ] && pp=$W:$O
PYTHONPATH=$pp setsid nohup python3 $E/bin/vllm serve $D/models/$1 --served-model-name $2 --port 8701 --max-num-seqs $3 \
  --max-num-batched-tokens 8192 --no-enable-prefix-caching --attention-backend FLASH_ATTN --scheduler-cls eb_sched.EB \
  > server_$2_$6.log 2>&1 < /dev/null & pid=$!
for j in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
python3 load.py http://localhost:8701 $2.jsonl $6 $((2 * $3)) $7 $8 >> load.log 2>&1; rc=$?
clean && log "$2 $6 rc $rc" || log "$2 $6 rc $rc BLENDER SEEN"
kill $pid; for j in $(seq 1 60); do [ "$(mem)" -lt 1000 ] && break; sleep 1; done
