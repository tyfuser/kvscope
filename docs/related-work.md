# Where kvscope sits

Notes from a literature pass in December 2026. The numbers quoted for other tools come from
their papers' abstracts and search snippets, not from re-running them.

## Three families of tools

| | answers | needs | examples |
|---|---|---|---|
| **Load generators** | what this server does under this load | the server, GPU time per question | `vllm bench serve`, GuideLLM, NVIDIA AIPerf, Etalon |
| **White-box simulators** | what any config / hardware would do | model architecture, kernel or operator profiles, often the engine's code | Vidur, LLMServingSim 2.0, ROSS, ServeCast, GAUSS, KernelSight-LM |
| **Online / queueing models** | when to scale out | live latency samples, a model per model-accelerator pair | approximate queueing models for autoscaling, Chiron |

kvscope has a tool in two of them: `tune` and `autotune` are load generators, and `twin` is a
simulator. The twin is calibrated differently from the white-box simulators.

## What is different about the twin

- **Black-box calibration from a live endpoint.** About four to eight minutes of requests to the
  server's OpenAI-compatible API, plus its Prometheus `/metrics`. It needs no model architecture,
  no kernel profiling and no access to the engine's code. The white-box simulators above fit
  per-operator or per-kernel latency models from offline profiling (Vidur, KernelSight-LM) or
  architecture inputs plus microbenchmarks (ServeCast). The cost of black-box calibration is
  that the twin knows only the server it was calibrated on: it cannot predict a GPU or model
  it has not seen.
- **Pre-registered validation, failures included.** Each held-out set is committed with its
  predictions before any truth is measured. The first three sets missed their bar (15%,
  17%, 14.8% mean error); the fourth passed (9.0%, 8/10 within 15%). A separate
  `--api-server-count` extension failed its pre-registration (10.7%, PD missed). All of
  these are published. The simulator papers we saw report accuracy on their own evaluation
  sets: Vidur and ROSS report under 5-6% median error. We know of none that commits
  predictions before measuring.
- **SLO goodput, not latency at a fixed rate.** The twin's output is the highest Poisson
  (or bursty) arrival rate at which 90% of requests meet both TTFT and TPOT SLOs. This is the
  number capacity planning needs, and it is what `tune` measures (goodput as in DistServe and
  AIPerf).

## Burstiness

Production LLM traffic is burstier than Poisson: inter-arrival CV above 1 (ServeGen;
BurstGPT on Azure OpenAI traces). Scheduling papers (Apt-Serve, Chiron) evaluate with Gamma
arrivals at CV above 1 and report SLO attainment falling as CV rises. Load generators
mostly default to Poisson. `--burstiness` adds Gamma arrivals to `tune`, `autotune` and the
twin. Before measuring, we pre-registered how much capacity CV 2 and 3 cost
([burst-prereg](validation/burst-prereg.md)).

## What kvscope does not do (yet)

- Multi-GPU parallelism, disaggregated prefill/decode, multi-replica routing. White-box
  simulators cover these. The twin has been validated on one GPU per server only.
- Predicting hardware or models it has not been calibrated on.
- SGLang in the twin. `tune` and `autotune` support it; the twin is vLLM only.

## Sources

- Vidur: [MLSys 2024](https://arxiv.org/abs/2405.05465)
- LLMServingSim 2.0: [arXiv 2511.07229](https://arxiv.org/pdf/2511.07229)
- Simulate Before You Scale (deployment planning without GPUs): [arXiv 2610.14255](https://arxiv.org/pdf/2610.14255)
- ROSS: [arXiv 2611.34978](https://arxiv.org/pdf/2611.34978)
- ServeCast: [arXiv 2611.37708](https://arxiv.org/pdf/2611.37708)
- GAUSS: [arXiv 2610.37989](https://arxiv.org/pdf/2610.37989)
- KernelSight-LM: [arXiv 2606.28565](https://arxiv.org/html/2606.28565v2)
- Approximate queueing model for SLO-driven autoscaling: [arXiv 2609.20957](https://arxiv.org/pdf/2609.20957)
- Etalon: [arXiv 2407.07000](https://arxiv.org/pdf/2407.07000)
- GuideLLM: [Red Hat Developer](https://developers.redhat.com/articles/2025/06/20/guidellm-evaluate-llm-deployments-real-world-inference)
- AIPerf goodput: [NVIDIA docs](https://docs.nvidia.com/aiperf/dev/tutorials/metrics-analysis/benchmark-goodput-with-ai-perf)
- BurstGPT: [arXiv 2401.17644](https://arxiv.org/html/2401.17644v4)
- ServeGen: [arXiv 2505.09999](https://arxiv.org/pdf/2505.09999)
- Apt-Serve: [arXiv 2504.07494](https://arxiv.org/pdf/2504.07494)
- Chiron: [arXiv 2501.08090](https://arxiv.org/pdf/2501.08090)
