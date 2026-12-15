#!/bin/bash
# Fleet-mode check: three vLLM replicas of Llama-3-8B (GPUs 0-2), scraped by a real Prometheus
# every 5 s, each loaded at its own rate by `vllm bench serve` (R8's workload: 768 in / 96 out,
# open loop, Poisson, 400 s). At 330 s into the load, kvscope reads the fleet from Prometheus
# (240 s window) and, at the same moment, each replica's own /metrics (60 s window).
# A fleet exporter runs beside it from the start of the load; its /metrics is saved at ~330 s.
# Afterwards `kvscope twin check` scores the twin on the three bench runs.
cd ~/kvscope-tune; export PYTHONPATH=srcfleet
L=Meta-Llama-3-8B-Instruct; D=fleet; mkdir -p $D/bench
CALS="rematch/l3cal1.json rematch/l3cal2.json rematch/l3cal3.json"
SLO="--slo-ttft 0.4 --slo-tpot 0.03"
RATES=(3.0 7.5 2.0)
cleanup() { docker rm -f kvs-fl0 kvs-fl1 kvs-fl2 kvs-prom kvs-ld0 kvs-ld1 kvs-ld2 >/dev/null 2>&1; }
cleanup
for g in 0 1 2; do
  docker run -d --name kvs-fl$g --gpus "\"device=$g\"" --network host --ipc host -v ~/models:/models:ro \
    vllm/vllm-openai:v0.32.0 --model /models/$L --served-model-name $L --port $((8101+g)) >/dev/null
done
cat > $D/prometheus.yml <<YML
global: {scrape_interval: 5s}
scrape_configs:
  - job_name: vllm
    static_configs:
      - {targets: ["localhost:8101"], labels: {pod: "vllm-r0"}}
      - {targets: ["localhost:8102"], labels: {pod: "vllm-r1"}}
      - {targets: ["localhost:8103"], labels: {pod: "vllm-r2"}}
YML
docker run -d --name kvs-prom --network host -v $PWD/$D/prometheus.yml:/etc/prometheus/prometheus.yml:ro \
  prom/prometheus:v3.5.0 --config.file=/etc/prometheus/prometheus.yml --web.listen-address=:9391 >/dev/null
for g in 0 1 2; do for i in $(seq 1 200); do curl -sf localhost:$((8101+g))/v1/models >/dev/null && break; sleep 3; done; done
echo "servers up $(date +%T)"
for g in 0 1 2; do
  r=${RATES[$g]}; n=$(python3 -c "print(int($r*400))")
  docker run -d --name kvs-ld$g --network host -v ~/models:/models:ro -v $PWD/$D/bench:/out --entrypoint vllm \
    vllm/vllm-openai:v0.32.0 bench serve --backend vllm --base-url http://localhost:$((8101+g)) --model $L \
    --tokenizer /models/$L --dataset-name random --random-input-len 768 --random-output-len 96 \
    --random-range-ratio 0 --ignore-eos --request-rate $r --num-prompts $n --seed $((g+1)) --num-warmups 0 \
    --save-result --save-detailed --result-dir /out --result-filename r$g-$r.json >/dev/null
done
echo "load start $(date +%T)"
python3 -m kvscope exporter --prometheus http://localhost:9391 --selector 'job="vllm"' --by pod --window 240 \
  --twin $CALS $SLO --port 9411 > $D/exporter.log 2>&1 &
EXP=$!
sleep 330
python3 -m kvscope headroom --prometheus http://localhost:9391 --selector 'job="vllm"' --by pod --window 240 \
  --step 5 --twin $CALS $SLO --json > $D/fleet.json 2> $D/fleet.err &
P=($!)
for g in 0 1 2; do
  python3 -m kvscope headroom http://localhost:$((8101+g)) --window 60 --twin $CALS $SLO --json > $D/direct$g.json 2>&1 &
  P+=($!)
done
wait "${P[@]}"  # not the exporter, which runs until killed
python3 -m kvscope headroom --prometheus http://localhost:9391 --selector 'job="vllm"' --by pod --window 240 \
  --step 5 --twin $CALS $SLO > $D/fleet.txt 2>&1
curl -s localhost:9411/metrics > $D/exporter_metrics.txt; kill $EXP
for g in 0 1 2; do docker wait kvs-ld$g >/dev/null; docker logs kvs-ld$g > $D/bench/load$g.log 2>&1; done
echo "load end $(date +%T)"
python3 -m kvscope twin check rematch/l3cal1.json $D/bench/r*.json $SLO > $D/check.txt 2>&1
python3 -m kvscope twin check rematch/l3cal1.json $D/bench/r*.json $SLO --json > $D/check.json 2>&1
cleanup
echo FLEET-DONE $(date +%T)
