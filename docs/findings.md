# What measuring vLLM carefully taught us

Things we found while building and validating kvscope on one A800 (vLLM 0.32, Qwen2.5
0.5B / 1.5B / 7B). Each links to the raw evidence. Some were surprises, and two are failures.

## 1. Four API server processes served less than two

`vllm serve --api-server-count N` runs N front-end processes beside the engine. On 0.5B, a
second process raised SLO capacity by 21% (128/128 tokens) and by 36% (64 in / 256 out, the
workload that streams the most tokens). A fourth process took part of that back:

| workload | 1 process | 2 | 4 |
|---|---|---|---|
| 0.5B 128/128 | 142.4 | **171.6** | 143.7 |
| 0.5B 64/256 | 84.0 | **114.0** | 105.1 |
| 0.5B 512/128 | 107.2 | 108.4 | 108.8 |
| 7B 256/128 | 24.1 | 24.2 | 23.7 |

req/s meeting TTFT/TPOT SLOs for 90% of requests, mean of two seeds. Workloads that were not
front-end-bound (longer prompts, the 7B) did not move. Our best explanation is that extra
front-end processes compete with the engine's own process for CPU. We have not profiled
this yet. In practice, on a machine like this one, use 2, not "as many as you can".
Evidence: [api-servers-results](validation/api-servers-results.md).

## 2. A Python load generator was measuring itself

Our own client parsed every streamed token in one process. Against 2-4 API processes it
fell behind its arrival schedule at 94-138 req/s and sent 5-85% of requests late. The capacity
it reported was the client's, not the server's. Nothing in the output said so. `tune` now
sends from several processes, records a per-rate `client_late` share, and flags any rate
where more than 5% of requests went out over 100 ms late. Any open-loop benchmark that
streams from one Python process can hit the same limit. Look for an equivalent check
before trusting a number above ~100 req/s. Evidence: CHANGELOG 0.6.1.

## 3. Near capacity a server can be in two states at the same rate

At a rate just under capacity, a decode-bound server can settle into a lightly loaded state
that meets the SLO, or into a congested one that does not: more running requests make each
step slower, and slower steps leave more requests running. A short measurement window can
land in the good state at a rate that will not hold. So `tune` re-runs the rate it is about
to report with a long window before reporting it. The twin reproduces the effect: on 0.5B the
same simulated rate settles or congests depending on the random seed (44 req/s: 100% vs 45%
attainment on two seeds).

## 4. Bursty arrivals: a prediction, not yet a measurement

Production traffic is burstier than the Poisson arrivals load tests use. Before measuring,
the twin predicts what inter-arrival CV 3 costs at the same mean rate: 7B 1024/256 loses 54%,
7B 512/512 9%, 1.5B 256/128 12%, 1.5B 2048/256 29%. These are committed in
[burst-prereg](validation/burst-prereg.md) with three bars. The measurement is queued and
will be reported whatever it shows.

## 5. The twin passed one held-out set after failing three

Each held-out set was pre-registered: predictions committed before any truth run. Sets 1-3
missed (15%, 17%, 14.8% mean error). Each miss was diagnosed and the cause fixed:
- Small models are CPU-paced near capacity, and the scheduler's CPU work overlaps the GPU
  rather than adding to it.
- A calibration term absorbed API-server hiccups.

Set 4 passed: 9.0% mean, 8/10 within 15%, 7B and 1.5B within 6% everywhere, 0.5B 8-25% under.
One passing set of 10 is a small sample. Evidence: [holdout4-results](validation/holdout4-results.md).

## 6. Two ideas that did not work

- **Starting `tune` at the twin's prediction saved no time.** The time goes into the rates
  near the knee (long adaptive windows and confirmation runs), not into the probe the
  prediction replaces. [guided-tune](validation/guided-tune.md)
- **Predicting `--api-server-count`.** The twin got the direction right but not the size
  (PD: +7% predicted, +36% measured), and it had no model of the loss past two processes.
  [api-servers-results](validation/api-servers-results.md)
