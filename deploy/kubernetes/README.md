# kvscope on Kubernetes

Three pieces, for a vLLM Deployment that Prometheus already scrapes (llm-d, the vLLM
production stack, KServe, or your own manifests). All of them run the PyPI package on a stock
`python:3.12-slim` image, so there is no kvscope image to build or trust.

| File | What it does |
|---|---|
| [calibrate-job.yaml](calibrate-job.yaml) | A one-off Job: calibrates the twin against one replica that gets no traffic (a staging pod, or one taken out of the Service), then prints the calibration. Run it once per model, GPU type and vLLM version. |
| [fleet-exporter.yaml](fleet-exporter.yaml) | A Deployment, a Service and a ServiceMonitor. It reads every replica from Prometheus every 30 s and exports fleet headroom and `kvscope_fleet_replicas_needed`. |
| [../../docs/grafana/keda-fleet.yaml](../../docs/grafana/keda-fleet.yaml) | A KEDA ScaledObject that sets the vLLM replica count to `kvscope_fleet_replicas_needed`. |

```bash
# 1. calibrate once (about 2 minutes), and keep the result as a ConfigMap
kubectl apply -f calibrate-job.yaml
kubectl wait --for=condition=complete job/kvscope-calibrate --timeout=15m
kubectl logs job/kvscope-calibrate | sed -n '/^{/,$p' > cal.json
kubectl create configmap kvscope-calibration --from-file=cal.json

# 2. the fleet exporter (edit PROMETHEUS, SELECTOR and the SLOs first)
kubectl apply -f fleet-exporter.yaml

# 3. optional: scale on it
kubectl apply -f ../../docs/grafana/keda-fleet.yaml
```

Things to set to your own values:
- the Prometheus address;
- the label selector for your vLLM pods;
- the label that names a pod (`pod` with the Prometheus Operator);
- your SLOs;
- the flags your vLLM pods run with (`--max-num-seqs`, `--max-num-batched-tokens`).

The twin's numbers are only as good as the calibration: calibrate on the same model, GPU
and vLLM version that the fleet runs. To check the twin on your own setup, run
`kvscope twin check` against `vllm bench serve` runs you already have.
