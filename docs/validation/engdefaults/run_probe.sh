#!/bin/bash
# Usage: run_probe.sh TAG MODELTAG   (on /data/yifan; refuses to start if blender runs or the GPU is in use)
D=/data/yifan; T=$1; M=$2; cd $D; export PYTHONPATH=$D/src PATH=$D/vllm-env/bin:$D/bin:$PATH
case $M in l3) N=Meta-Llama-3-8B-Instruct;; q7) N=Qwen2.5-7B-Instruct;; q15) N=Qwen2.5-1.5B-Instruct;; esac
d=$D/engdefaults/$T; mkdir -p $d; L=$d/probe.log
pgrep -x blender >/dev/null && { echo "$(date +%T) blender running, not starting" >> $L; exit 1; }
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1000 ] && { echo "$(date +%T) GPU in use" >> $L; exit 1; }
echo "$(date +%T) $M start load $(cut -d' ' -f1-3 /proc/loadavg)" >> $L
CUDA_VISIBLE_DEVICES=0 setsid nohup vllm serve $D/models/$N --served-model-name $N --port 8701 > $d/server_$M.log 2>&1 < /dev/null &
echo $! > $d/pid
for i in $(seq 1 200); do curl -sf localhost:8701/v1/models >/dev/null && break; sleep 3; done
python3 $D/engdefaults/${P:-probe}.py http://localhost:8701 $D/gpus2/$T/cal/${M}cal1.json $d/${P:-probe}_$M.json > $d/${P:-probe}_$M.log 2>&1
echo "$(date +%T) $M exit $? load $(cut -d' ' -f1-3 /proc/loadavg) blender $(pgrep -xc blender)" >> $L
kill $(cat $d/pid); for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 1000 ] && break; sleep 2; done
echo "$(date +%T) $M stopped" >> $L
