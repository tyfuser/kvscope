#!/bin/bash
# One host: kernel test, then stock FA2, split FA2 (overlay copy, installed package untouched), FlashInfer.
# Usage: run.sh RATE...   (request rates for the collapse test)
D=/data/yifan; W=$D/mixtax; cd $W; E=$D/vllm-env; SP=$E/lib/python3.12/site-packages
export PYTHONPATH=$D/src PATH=$E/bin:$PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
log() { echo "$(date '+%F %T') $*" | tee -a run.log; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
clean() { ! pgrep -x blender >/dev/null; }
clean && [ "$(mem)" -lt 1000 ] || { log "busy, not starting"; exit 1; }
rm -f serve_*.jsonl
[ -s micro.json ] || { python3 micro.py micro.json > micro.log 2>&1; log "micro rc $?"; }
if [ ! -d overlay ]; then
  mkdir overlay; cp -rs $SP/vllm overlay/vllm; f=overlay/vllm/v1/attention/backends/flash_attn.py
  rm $f; cp $SP/vllm/v1/attention/backends/flash_attn.py $f; patch -s $f split.diff
  python3 - $f <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
i = s.index("self.split_mixed_batch = (")
s = s[:i] + "self.reorder_batch_threshold = 1\n        " + s[i:]
open(p, "w").write(s)
PY
fi
for arm in stock split flashinfer; do
  clean || { log "blender, stop"; break; }
  pp=$D/src; [ $arm = split ] && pp=$W/overlay:$D/src
  b=FLASH_ATTN; [ $arm = flashinfer ] && b=FLASHINFER
  PYTHONPATH=$pp setsid nohup python3 $E/bin/vllm serve $D/models/Qwen2.5-1.5B-Instruct --served-model-name q15 --port 8701 \
    --max-num-seqs 1024 --attention-backend $b > server_$arm.log 2>&1 < /dev/null & pid=$!
  for j in $(seq 1 150); do curl -sf localhost:8701/v1/models >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
  log "$arm up: $(grep -o 'Using .*attention backend out' server_$arm.log | head -1)"
  for b in 128 256 512; do for r in 0 100; do python3 serve.py http://localhost:8701 serve_$arm.jsonl step $b $r >> serve_$arm.log 2>&1; done; done
  for r in "$@"; do python3 serve.py http://localhost:8701 serve_$arm.jsonl rate $r >> serve_$arm.log 2>&1; done
  clean && log "$arm done" || log "$arm done BLENDER SEEN"
  kill $pid; for j in $(seq 1 60); do [ "$(mem)" -lt 1000 ] && break; sleep 1; done
done
log MIXTAX-DONE
