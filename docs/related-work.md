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

## Survey update, 2026-12-20: accuracy claims, intervals, directions
### What others predict, and how they check it

We read seven 2026 simulators and planners: abstracts, evaluation sections, and limitations. Numbers
are as the papers report them, not reproduced.

| System | Predicts | Calibration | Hardware | Headline error | Intervals | Prospective test |
|---|---|---|---|---|---|---|
| [Frontier](https://arxiv.org/abs/2605.21312) | latency, throughput, SLA frontiers; co-location, PD and AF disaggregation | operator profiling per GPU | 16×H800, vLLM 0.10 | throughput < 4%, E2E 2.6-6.4% | no | no |
| [ServeCast](https://arxiv.org/abs/2611.37708) | mean throughput, TTFT, TPOT (closed loop) | 3 coefficients from 2-5 GPU-minutes of microbenchmarks | A100, H100, RTX 3090 Ti; ≤ 8B | throughput 6.4%, TTFT 11.9%, TPOT 7.5% MAPE | CIs on measurements only | held-out models, not prospective |
| [BLIS](https://arxiv.org/abs/2610.14255) ("Simulate Before You Scale") | step, E2E, TTFT, ITL, tails; SLO config search | global fit, no per-GPU profiling | H100, A100, L40S | E2E 6.7% median; A100 15.7%, L40S 13.3% | no | held-out GPUs and models |
| [KernelSight-LM](https://arxiv.org/abs/2606.28565) | kernels, TTFT, TPOT, throughput | datasheet + microbenchmarks (tier A); one target sweep (tier B) | A100, H200, L40S; GB200 held out | throughput 2.7-3.0%; TTFT up to 74% near saturation | no | held-out generation |
| [ROSS](https://arxiv.org/abs/2611.34978) | iteration time, E2E, TPOT, TTFT; reuses vLLM/SGLang scheduler code | ~30 GPU-hours of traces | H200, B200 | E2E 5.3%, TPOT 4.5% median | no | partly held-out models |
| [inference-fleet-sim](https://arxiv.org/abs/2603.16054) | fleet size for a P99 TTFT SLO | hand-set constants | none run | not measured | no | no |
| [GAUSS](https://arxiv.org/abs/2610.37989) | TTFT/TBT distributions, sustainable rate | — | — | evaluation not read (PDF unreadable) | — | — |

### Where kvscope differs

1. **It predicts what an operator asks: the highest request rate that still meets a TTFT and TPOT
   SLO for 90% of requests, measured open-loop.** The papers report latency or throughput error at
   given loads. Capacity is a harder target: near the knee, a 3% step-time error moves capacity by
   10-50% (see [validation/cpu-regime.md](validation/cpu-regime.md)). Their error figures and ours
   are not comparable, and saying so is part of the contribution.
2. **Pre-registered, prospective validation.** Every round's predictions are written and hashed
   before the truth is measured, with pass/fail criteria fixed in advance. Failed rounds stay in
   the record: 151 points in 15 rounds. None of the seven does this. Their held-out splits are
   retrospective.
3. **Prediction intervals checked against their own coverage.** kvscope prints an 80% interval and
   backtests it in time order (74% over 143 points, see
   [validation/intervals](validation/intervals/README.md)). None of the seven gives intervals on its
   predictions.
4. **Ground-truth noise is measured, not assumed away.** The same command rerun hours apart moved a
   capacity by 30%. kvscope now flags such "soft" capacities and measures them 4 times
   ([validation/longprompt](validation/longprompt/README.md)). ServeCast and BLIS report measurement
   CIs or CVs (BLIS < 5%), but on mean metrics at fixed load, where noise is much smaller than at
   the knee.
5. **Workstation and consumer GPUs, a vGPU, and CPU-bound small models.** RTX 5090, 4090, PRO 5000,
   5880 Ada (vGPU), plus A800, with models from 0.5B to 8B. The papers centre on H100/H200/B200 and
   models of 8B and up. Only ServeCast (RTX 3090 Ti) and BLIS (L40S) touch this space, and both
   report their largest errors there.
6. **Calibration cost.** About 5 minutes per model on the target, against ServeCast's 2-5 GPU-minutes,
   BLIS's zero and ROSS's 30 GPU-hours. kvscope sits with ServeCast: cheap enough to run on the
   machine you will serve on.

### Directions, ranked by value for the effort

1. **Paper-grade write-up of what is already there.** Contribution: SLO-capacity prediction with
   pre-registration, honest intervals and measured truth noise. Venue fit: a workshop paper (e.g.
   MLSys or EuroSys workshops) now; a full paper needs direction 3. Effort: days. Most of the text
   is already in docs/validation.
2. **Intervals that know about rounds.** The 74% coverage comes from shared per-round bias. Options:
   - a hierarchical (random-effects) interval;
   - a per-GPU bias learned from a short anchor run on the target (`decode_scale` exists; validate it).
   
   Pre-register a coverage target. Effort: a week, mostly measurement.
3. **Breadth where reviewers will look.** One datacenter GPU (H100 or L40S), one MoE model, and one
   other engine (SGLang). That allows comparison with ServeCast and BLIS on their own ground: report
   their metric (throughput/TPOT MAPE) beside ours (SLO capacity). Effort: needs hardware access.
4. **CPU-bound small models** ([validation/cpu-regime.md](validation/cpu-regime.md)). Fit the API
   server's delivery ceiling and the engine's per-sequence cost from direct closed-loop runs instead
   of a CPU-seconds regression. KernelSight-LM names host overhead as its weak point too. Effort: a
   few days on one GPU with Qwen2.5-0.5B.
5. **Qwen over-prediction exposed by the ctx_ref fix.** After the fix, Qwen2.5-7B/1.5B are biased
   +5-10% on some GPUs. Likely a missing per-step cost that scales with batch, not context. Effort:
   a backtest-driven diagnosis, then the next pre-registered round.

### Sources (this survey)

- Frontier: https://arxiv.org/abs/2605.21312
- ServeCast: https://arxiv.org/abs/2611.37708
- BLIS ("Simulate Before You Scale"): https://arxiv.org/abs/2610.14255
- KernelSight-LM: https://arxiv.org/abs/2606.28565
- ROSS: https://arxiv.org/abs/2611.34978
- inference-fleet-sim: https://arxiv.org/abs/2603.16054
- GAUSS: https://arxiv.org/abs/2610.37989
