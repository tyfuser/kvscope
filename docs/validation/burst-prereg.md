# Pre-registration: capacity under bursty arrivals (2026-12-13)

Committed before any bursty run was measured.

**Question.** Load tests (kvscope `tune`, `vllm bench serve`, most papers) use Poisson
arrivals: inter-arrival CV = 1. Production LLM traffic is burstier (CV > 1: BurstGPT,
ServeGen). How much capacity does a Poisson benchmark overstate, and can the twin, which was
calibrated without any bursty traffic, predict it?

**Arrivals.** Gamma inter-arrival times with CV 1 (Poisson), 2, 3 at the same mean rate
(`--burstiness`).

**Setup.** One A800 per run, vLLM v0.32.0 defaults, `kvscope tune --client-procs 8
--max-duration 180 --seed {1,2}` (180 s because bursts make windows noisier), two seeds per
point. Truth per point: mean over seeds of the midpoint of [last pass, first fail], as in
the held-out sets. Calibrations: `v2cal{1,2,3}`, the same as held-out set 4.

**Twin predictions** (median of three calibrations, `evalburst.py`, EngineSpec defaults):

| key | scenario (SLO TTFT / TPOT) | CV 1 | CV 2 | CV 3 |
|---|---|---|---|---|
| U1 | 7B 1024/256 lognormal (1 s / 40 ms) | 7.22 | 6.62 (-8%) | 3.35 (-54%) |
| U2 | 7B 512/512 lognormal (1 s / 40 ms) | 8.29 | 8.13 (-2%) | 7.55 (-9%) |
| U3 | 1.5B 256/128 lognormal (0.5 s / 20 ms) | 92.63 | 91.37 (-1%) | 81.18 (-12%) |
| U4 | 1.5B 2048/256 fixed (1.5 s / 40 ms) | 15.58 | 11.81 (-24%) | 11.12 (-29%) |

0.5B is left out on purpose: it runs CPU-paced near capacity, where the twin's simulation is
bistable (the same rate settles or congests depending on the seed), so its bursty
predictions are not monotone in CV. That is a known limit, not something to test here.

**Bars.**
1. *Finding (twin-independent):* measured capacity at CV 3 is at least 5% below CV 1 in at
   least 3 of 4 scenarios.
2. *Twin, relative:* for the 8 bursty points, the predicted change vs CV 1 is within ±10
   percentage points of the measured change in at least 6 of 8.
3. *Twin, absolute:* mean absolute error over the 8 bursty points at most 15%.

Results go in burst-results.md, whatever they are.
