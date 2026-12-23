#!/bin/bash
# Serving arms, after the first try of run.sh lost the split and FlashInfer arms at start-up:
# - split.diff names a variable vLLM 0.32 does not have (fa_versions; here fa_version);
# - FlashInfer compiles its 6:1 kernel on first use and did not find libcudart (LIBRARY_PATH below).
# Then every arm at the higher rates. Usage: run2.sh LOW1 LOW2 HIGH1 HIGH2
D=/data/yifan; W=$D/mixtax; cd $W; E=$D/vllm-env; SP=$E/lib/python3.12/site-packages; L=run2.log
export PATH=$E/bin:$PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 FLASHINFER_WORKSPACE_BASE=$W/ficache
log() { echo "$(date '+%F %T') $*" | tee -a $L; }
mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
clean() { ! pgrep -x blender >/dev/null; }
for j in $(seq 1 60); do [ "$(mem)" -lt 1000 ] && break; sleep 1; done
clean && [ "$(mem)" -lt 1000 ] || { log "busy, not starting"; exit 1; }
mkdir -p lib ficache; ln -sf "$(find $SP/nvidia* -name 'libcudart.so*' | head -1)" lib/libcudart.so
export LIBRARY_PATH=$W/lib
sed -i 's/fa_versions == {2}/fa_version == 2/' overlay/vllm/v1/attention/backends/flash_attn.py
[ -s crossover.json ] || { PYTHONPATH=$D/src python3 crossover.py crossover.json > crossover.log 2>&1; log "crossover rc $?"; }
rm -f serve_split.jsonl serve_flashinfer.jsonl serve2_*.jsonl
for arm in split flashinfer stock; do
  clean || { log "blender, stop"; break; }
  pp=$D/src; [ $arm = split ] && pp=$W/overlay:$D/src
  b=FLASH_ATTN; [ $arm = flashinfer ] && b=FLASHINFER
  PYTHONPATH=$pp setsid nohup python3 $E/bin/vllm serve $D/models/Qwen2.5-1.5B-Instruct --served-model-name q15 --port 8701 \
    --max-num-seqs 1024 --attention-backend $b > server_${arm}_b.log 2>&1 < /dev/null & pid=$!
  ok=0; for j in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 2; done
  [ $ok = 1 ] || { log "$arm FAILED TO START"; continue; }
  log "$arm up"
  s() { PYTHONPATH=$D/src python3 serve.py http://localhost:8701 "$@" >> serve_${arm}_b.log 2>&1 || log "$arm $* FAILED"; }
  if [ $arm != stock ]; then
    for n in 128 256 512; do for r in 0 100; do s serve_$arm.jsonl step $n $r; done; done
    s serve_$arm.jsonl rate $1; s serve_$arm.jsonl rate $2
  fi
  s serve2_$arm.jsonl rate $3; s serve2_$arm.jsonl rate $4
  clean && log "$arm done" || log "$arm done BLENDER SEEN"
  kill $pid; for j in $(seq 1 90); do [ "$(mem)" -lt 1000 ] && break; sleep 1; done
done
log MIXTAX2-DONE
