# A calibrated, pre-registered digital twin for vLLM capacity planning

*kvscope technical report, draft for release 0.8.0 (branch `feat/next`).*

Every number in this report is copied from, or recomputed from, a file in this repository,
and the file is linked next to it. Code is cited by its path from the repository root
(`src/kvscope/...`). The figures are produced by
[`make_figs.py`](make_figs.py), which reads those files and stops if a round's mean error does
not match the value the round's result file states.

## Abstract

Teams that serve LLMs with vLLM keep asking the same question in different forms: what request
rate can this server sustain while meeting a latency SLO, and what happens if the workload or
a flag changes? A careful load test answers it for one configuration in 4 to 25 minutes of
GPU time ([guided-tune.md](../validation/guided-tune.md)), with a run-to-run spread of several percent. kvscope has two tools for it. `tune`
is an open-loop load tester that measures the highest Poisson arrival rate at which 90% of
requests meet both a TTFT and a TPOT SLO. `twin` is a discrete-event simulator of the vLLM v1
scheduler whose cost model is calibrated in about two minutes through the server's public
API and `/metrics`, with no model architecture, kernel profiles or engine source. This report
describes both and scores the twin against `tune` in eleven rounds in which the twin's
predictions were committed to git before the truth was measured, on one A800 GPU with vLLM
0.32. The first three held-out sets failed their bar (15%, 17%, 14.8% mean absolute error);
each failure was diagnosed, and the fourth passed (9.0%, 8/10 within 15%). On Llama-3-8B, a
model family the twin had not seen, it beat Vidur in two pre-registered head-to-heads (10.0%
vs 13.0%, then 10.3% vs 16.4% mean error). Over all 106 pre-registered points the mean error
is 10.8%, with 81 within 15%. Three rounds failed outright and are reported with their causes:
predicting `--api-server-count`, the capacity cost of bursty arrivals, and one knob of a
what-if report. The twin's 80% prediction intervals covered only 3 of 8 points in the latest
head-to-head because a whole calibration session ran about 10% low; a study of that drift
is being measured and is left as a placeholder (Section 5.7).

## 1. The problem

An LLM serving team asks capacity questions all the time:

- How many requests per second can one replica take before p90 latency breaks the SLO?
- How many replicas do we need for next month's peak?
- If prompts double in length, or the TPOT target tightens from 50 to 30 ms, how much
  capacity do we lose?
- Is `--max-num-seqs 256` better than the default for our traffic?

The honest way to answer is to load the real server until it fails. That is slow and noisy,
for reasons that kvscope ran into one by one ([docs/validation.md](../validation.md),
[docs/tune-methodology.md](../tune-methodology.md)):

- **Short windows overstate capacity.** Just above capacity an open-loop queue grows for a
  while before latency breaks. In one experiment attainment was still 100% over a 20 s
  window while the queue had grown by 27 requests and TTFT had risen 3.7× from start to end
  ([docs/validation.md](../validation.md), "What the experiments changed").
- **Fixed windows are noisy.** Four independent 20 s-window runs of the same Qwen2.5-7B
  server gave 7.58, 8.09, 6.63 and 8.42 req/s (CV 10.2%), and were biased upward by about 9%
  because a 3 s warm-up was shorter than a request's ~9 s lifetime
  ([docs/validation.md](../validation.md), §3).
- **Servers are bistable near capacity.** The same rate can settle into a lightly loaded state
  that meets the SLO or a congested one that does not. On Qwen2.5-0.5B at 34 req/s one run
  held 12 ms steps with 190 running and another collapsed to 30 ms steps with 520 running
  ([cpu-regime.md](../validation/cpu-regime.md)).
- **It costs GPU time per question.** With adaptive windows and a confirmation run, one 7B
  `tune` takes about 14 minutes ([docs/validation.md](../validation.md), §3). A what-if grid
  of a few dozen configurations is a day of GPU time.

A simulator answers in seconds, but only if it is right about the server in front of it.
Published simulators of LLM serving fit their cost models from offline kernel or operator
profiles ([docs/related-work.md](../related-work.md)). That needs the model architecture,
access to the engine and, in practice, profiles that age as kernels change. kvscope's twin
takes the other path: a short black-box calibration of the running server, and a simulator
of the scheduler the server actually runs. The price is that it knows only the server it was
calibrated on. Whether that trade works is an empirical question, so most of this report is
the evidence.

## 2. Measurement: `tune`, the ground truth

Every accuracy number in this report compares a twin prediction with a `tune` measurement,
so the measurement comes first. The full method is in
[docs/tune-methodology.md](../tune-methodology.md); this section summarises the parts that
matter for scoring.

**Capacity.** A request meets the SLO when TTFT ≤ the TTFT target **and** TPOT ≤ the TPOT
target, with TPOT = (latency − TTFT) / (output tokens − 1). Attainment is the share of
arriving requests that met it, failed requests counting as misses. The max sustainable rate
is the highest tested rate with attainment ≥ 90% and a queue in steady state. The SLO and
goodput definitions follow DistServe ([docs/tune-methodology.md](../tune-methodology.md),
"Definitions").

**Open loop.** A closed-loop probe (c = 1, 2, 4, … requests in flight) only sets the range of
rates to test. The sweep itself draws Poisson arrival times from a seeded generator and sends
each request at its scheduled time whether or not earlier ones have finished. Latency is
measured from the *scheduled* arrival, so a client that falls behind charges the delay to the
server instead of hiding it (no coordinated omission). Arrivals during a warm-up of
max(`--warmup`, 2 × median request latency) are sent but not measured, and every measured
request is drained, including ones that finish after the window
([docs/tune-methodology.md](../tune-methodology.md), Step 2).

**Adaptive windows.** Requests that overlap share decode batches, so their outcomes are
correlated. `tune` groups arrivals into blocks of max(2 s, median latency), treats each block
as one observation (batch means), and stops a rate as soon as a 99% interval on attainment
lies entirely above or below 90%, after at least 10 s and three blocks, up to 90 s. The full
window then overrules an early pass. After bisection the rate about to be reported is re-run
with a long window (max(30 s, 6 × median latency)), because a bistable server can pass a
short window at a rate it will not hold. On the 7B workload this brought the run-to-run CV
from 10.2% (fixed 20 s windows, 4 runs) to 3.9% (3 runs)
([docs/tune-methodology.md](../tune-methodology.md), "Adaptive windows";
[docs/validation.md](../validation.md), §3).

**Steady-state check.** A rate fails when the server-reported queue's least-squares growth
over the window is at least max(4, mean running) requests **and** the median TTFT of the last
third of arrivals is more than 1.5× that of the first third
([docs/tune-methodology.md](../tune-methodology.md), Step 3).

**Client limits.** At 94-138 req/s a single Python client process fell behind its arrival
schedule and sent 5-85% of requests late, so it measured itself. `tune` now sends from
several processes and records the share of requests sent more than 100 ms late per rate
(`client_late`); the `--api-server-count` round refused any run where it exceeded 1%
([api-servers-results.md](../validation/api-servers-results.md); CHANGELOG 0.6.1).

**Truth for scoring.** The reported max sustainable rate is a lower bound whose distance to
the real cliff varies by run. From the second held-out set on, the truth for a scenario is,
per seed, the midpoint between the highest passing rate and the lowest failing rate above it,
averaged over seeds (two or three) ([holdout2-prereg.md](../validation/holdout2-prereg.md);
`truth_from_reports` in `src/kvscope/validation.py`). The first held-out set used the mean of
the reported rates, as its pre-registration said ([holdout-prereg.md](../validation/holdout-prereg.md)).

**Known limits of the truth.** Rates within about 5% of capacity can stay undecided after
90 s ([docs/validation.md](../validation.md), "Open observations"); `tune`'s TTFT runs about
7 ms higher than `vllm bench serve` because it measures from the scheduled arrival
([docs/validation.md](../validation.md), §4); and one open question about window length in
KV-bound regimes is being tested (Section 6.4).

## 3. The twin

The twin lives in `src/kvscope/twin.py` (standard library only). It has three parts: a
calibration that measures a running server, a cost model fitted from it, and a discrete-event
simulation of the vLLM v1 scheduler that uses the cost model.

### 3.1 What calibration measures

`calibrate()` sends requests to `/v1/completions` and reads `/metrics` before and after each
phase. It never needs the model weights or the engine's code. Every run draws fresh prompts
so a repeated calibration cannot hit the prefix cache. The phases, in order
(`src/kvscope/twin.py`, `calibrate`):

| phase | what is sent | what is fitted |
|---|---|---|
| idle | 5 sequential 16-token requests | TTFT on an idle server |
| decode vs batch | B requests released together, 32-token prompts, B = 1, 2, 4, …, 64, 96, 128, 192, 256, 384, 512; 128 output tokens below B = 96, 384 above | decode step time vs batch size, as a lookup table; stops when the engine admits fewer than 0.75 B |
| decode vs context | B = 8, 32, 128 with 2048-token prompts | cost per cached context token per step, per batch size |
| mixed steps | 16 and 64 background decodes plus one injected prompt of 256-8000 tokens; 32 decodes at ~2048 context plus a 1024-token prompt | in-step prefill cost vs prompt length; extra decode-attention cost in a step that also prefills (`ctx_mixed`) |
| prefill | prompts of 128, 256, … up to 16k tokens, 3 repeats each | prefill cost per token and its quadratic attention growth, from vLLM's engine-side histograms |
| arrival sample | open-loop 512-token prompts onto 32 busy decodes | recorded but no longer used (Section 6.3) |
| front end | counter deltas of API-server CPU seconds per phase, plus two bursts | API-server CPU per request, per prompt token, per step and per output token (non-negative least squares) |
| limits | `vllm:cache_config_info`, most sequences ever running | KV cache size in tokens, block size, batch cap |

One calibration took 164-165 s on the A800 for Llama-3-8B ([vidur-prereg.md](../validation/vidur-prereg.md)).

### 3.2 Cost model

A simulated step takes (`TwinModel` and `simulate` in `src/kvscope/twin.py`):

```
gpu  = decode(B) + c(B) · Σ decode contexts
     + [if the step prefills] prefill(P, chunks) + ctx_mixed · Σ decode contexts
step = max(gpu, cpu_per_seq · running)
```

- `decode(B)` interpolates the measured table. Beyond the largest measured batch it follows a
  line fitted to the upper quarter of the table, not the slope of the last two points, which
  one noisy point can double.
- `c(B)`, the cost per cached context token, comes from the context phase. Since the per-batch
  change adopted in Section 5.6 it is a table at batches 8, 32 and 128, interpolated in
  log batch size and flat beyond its ends (`ctx_cost_at`); older calibrations keep one value.
- `prefill(P, chunks)` interpolates the in-step prefill costs measured in mixed steps, plus
  the attention term for each chunk's earlier context. For each prompt length the lowest
  observed gap is used, because on small models the gap seen at batch 64 also holds API
  delivery hiccups (0.5B: 170-270 ms at batch 64 vs 3 ms at batch 16 for a 300-token
  prefill; [diagnosis.md](../validation/diagnosis.md), §7).
- `ctx_mixed` is fitted from the batch-16 short-context and batch-32 long-context mixed
  points only. Fitting it from a batch-64 point made it 0 in some 1.5B calibrations and
  67 ns in others (CHANGELOG 0.6.0).
- **The CPU-bound regime.** Profiling Qwen2.5-0.5B with py-spy showed GPU waits at only
  13-17% of the engine process's time at batch 64-256, and steps of about 42-56 µs per running
  sequence under sustained load ([cpu-regime.md](../validation/cpu-regime.md)). vLLM prepares the next
  step on the CPU while the GPU runs the current one, so the CPU work bounds the step rather
  than adding to it: the `max(…)` above. `cpu_per_seq` is measured as engine step / batch in
  the decode runs where both the engine and the client slowed to a CPU pace; those points are
  kept out of the decode table. This change came from the third held-out set (Section 5.1).

### 3.3 The simulated scheduler

`simulate()` generates `n` arrivals (Poisson, or Gamma with a given inter-arrival CV),
lengths from the workload's fixed or lognormal distribution, and runs the scheduler step by
step:

- **Running requests first**, in admission order. A decoding request takes one token of the
  step's token budget (`--max-num-batched-tokens`, default 8192); a request still prefilling
  takes as many prompt tokens as the budget leaves (chunked prefill).
- **Admission.** Waiting requests are admitted while budget remains and fewer than
  `--max-num-seqs` are running. As in vLLM v1, nothing is admitted in a step that had to
  preempt.
- **KV blocks and preemption.** Each request holds ⌈tokens / 16⌉ blocks. When a request needs
  a block and none is free, the newest running request is preempted by recompute: its blocks
  are freed and it goes back to the head of the queue with its generated tokens folded into
  the prompt. With prefix caching (vLLM's default) a resumed request finds its freed blocks
  as cache hits.
- **The API server as a queue.** When the calibration measured API-server CPU, a single
  FIFO server sits in front of the engine. It takes in each request (`fe_req + fe_tok ·
  prompt tokens`) before the engine sees it, and delivers each step's output
  (`fe_step + fe_gen · tokens`). Output that piles up while it is busy goes out as one batch.
  TTFT and TPOT are measured at delivery, as a client would see them.

Capacity is found as `tune` finds it. For a candidate rate the twin simulates about 90 s of
traffic (at least 1500 requests, at most 12000) with seeds 0 and 1, discards the first 15%
of the horizon as warm-up, and passes the rate if mean attainment is ≥ 90% and the run is
stable: fewer than 2% of measured requests unfinished, and requests in the system late in
the run not above 1.5× the mid-run count plus 10. A bisection finds the highest passing rate
(`predict_capacity`). A prediction from three calibrations is their median. One prediction
takes about 5 s on a laptop ([vidur-prereg.md](../validation/vidur-prereg.md)).

### 3.4 What the twin does not model

Multi-GPU parallelism, disaggregated prefill/decode, multi-replica routing, SGLang,
speculative decoding, and any hardware or model it was not calibrated on
([docs/related-work.md](../related-work.md), "What kvscope does not do"). Prompts are
synthetic and share no prefixes.

## 4. Method

### 4.1 Pre-registration

Each scored round follows the same protocol, written into its pre-registration file:

1. Freeze the model code at a named commit.
2. Calibrate (usually three times per server) and predict every scenario; the prediction is
   the median over calibrations, the min-max their spread.
3. Commit the scenarios, the predictions and a pass bar stated in advance. Since 0.7.0,
   `kvscope validate plan` writes the predictions with a SHA-256 over them, and `validate
   score` refuses a plan whose predictions were edited afterwards (`check_plan` in
   `src/kvscope/validation.py`).
4. Only then run `tune` on fresh servers, one GPU per run, and score.
5. Publish the result whatever it is. A set used to diagnose a miss no longer counts as
   held-out for the next model version.

Where the commit order could be questioned, the files say so. For example, in the second
held-out set the prediction script was still running when the first truth lines appeared in
the A800 log; the script never reads truth files ([holdout2-predictions.md](../validation/holdout2-predictions.md)).
In the per-batch context-cost test, seven of the eight scenarios had been measured but not
copied off the server or looked at when the predictions were written
([ctxtable/README.md](../validation/ctxtable/README.md)).

### 4.2 Truth

Truth is the mean over seeds of the midpoint of [last pass, first fail] (Section 2). For the
three rounds whose raw `tune` reports are in the repository (`vidur/runs`, `rematch/runs`,
`confirm/runs`), `make_figs.py` recomputes every truth from them and gets the published
values.

### 4.3 The benchmark gate

[`twin_bench.py`](../validation/twin_bench.py) scores the twin, or a variant of it, on all 38 measured
scenarios at once: held-out sets 2, 3 and 4 on Qwen2.5 (10 each) and the eight Llama-3-8B
scenarios of the first Vidur comparison ([twin-bench.md](../validation/twin-bench.md)). A change must hold
on every set: one that helps one set and hurts another fits that set, not the server. Sets 2
and 3 were scored while the twin was developed, so this gate is in-sample for them; a change
found with it is still confirmed on new, pre-registered scenarios before it is adopted
(Section 5.5).

### 4.4 Setup

One NVIDIA A800-SXM4-80GB per run, vLLM 0.32.0 (official Docker image), Qwen2.5-Instruct
0.5B, 1.5B and 7B, and Meta-Llama-3-8B-Instruct ([docs/validation.md](../validation.md);
[vidur-prereg.md](../validation/vidur-prereg.md)). Synthetic prompts with no shared prefixes, `ignore_eos`
so every request generates its full output length.

## 5. Results

![Predicted vs measured capacity for all 106 pre-registered points](fig/scatter.svg)

*Figure 1. Every pre-registered point, as predicted at the time by the model version under
test (so the early points are from older versions). Over all 106 the mean absolute error is
10.8%, 81 are within 15%, and 55 are under-predictions (computed by `make_figs.py`).*

### 5.1 The held-out sets on Qwen2.5

| set | model version | scenarios | mean abs. error | within 15% | bar met? | source |
|---|---|---|---|---|---|---|
| 1 (K-T) | 5ad9ab6 (0.4.x twin) | 10 | 15% | 6/10 † | no | [holdout-results.md](../validation/holdout-results.md) |
| 2 (U-AD) | 0.5.0 | 10 | 17% | 5/10 | no | [holdout2-results.md](../validation/holdout2-results.md) |
| 3 (BA-BJ) | 83194b9 (CPU bound) | 10 | 14.8% | 7/10 | no | [holdout3-results.md](../validation/holdout3-results.md) |
| 4 (BK-BT) | 2adbe74 (0.6.0) | 10 | 9.0% | 8/10 | **yes** | [holdout4-results.md](../validation/holdout4-results.md) |

The bar for every set was mean |error| ≤ 10% and at least 8/10 within ±15%. † Set 1 counted
"within ±15% or inside the measured interval".

Each failure was diagnosed on the failed set, and the next set tested the fix:

- **Set 1: over-prediction (8 of 10).** The two largest misses, O (+21% vs the interval
  midpoint) and R (+21%), were sudden collapses: TPOT p50 jumped from 5-8 ms to 25-60 ms
  within one rate step, and the twin placed the collapse later than the server
  ([holdout-results.md](../validation/holdout-results.md)). The diagnosis found two causes that were not the
  twin's cost model. `tune` reported the next lower passing rate after a failed confirmation
  without bisecting the gap, so in L two of three runs reported about 4.1 req/s while their
  first failing rate was 5.6-5.8; that was fixed in `tune` (5660406). And the decode probe
  stopped at batch 128 on the small models, so scenarios running 200-400 sequences rested on
  the slope of the last two points; the probe gained points at 96, 192 and 384, after which
  three calibrations agreed within about 1% at batch 300 ([diagnosis.md](../validation/diagnosis.md), §1-2).
- **Set 2: small models at high rates.** The weak spot was named in advance. The three
  largest over-predictions (X +27%, AA +22%, AB +53%) ran 206-242 sequences at their
  predicted capacity, where the decode probe had seen 0.5B and 1.5B go at a CPU pace from
  batch 192 up. 7B across sets 1-2 had 7% mean error (6/7 within 15%), the small models 17%
  (6/13) ([holdout2-results.md](../validation/holdout2-results.md)). This led to the profiling in
  [cpu-regime.md](../validation/cpu-regime.md) and the CPU bound of Section 3.2.
- **Set 3: calibrations disagreed near the cliff.** The CPU bound fixed BD and BI (BI went
  from +49% under 0.5.0 to 0%) but left BE, BG and BH over by 28-37%. For BG and BH one of the
  three 1.5B calibrations predicted the truth almost exactly and the other two were 30-35%
  higher ([holdout3-results.md](../validation/holdout3-results.md)). Swapping one part of the fit at a time
  traced the spread to the prefill table (17% of capacity) rather than the front-end or
  arrival terms (< 1.5%), and from there to API hiccups in the batch-64 mixed points
  ([diagnosis.md](../validation/diagnosis.md), §6-7). `ctx_mixed` was refitted from the batch-16 and
  batch-32 points; the three 1.5B calibrations then disagreed by 39-53 ns instead of 0 vs
  67 ns (CHANGELOG 0.6.0).
- **Set 4: passed.** 9.0% mean error, 8/10 within 15%; 7B at +2% and −6%; 1.5B within 6% on
  all four; the min-max range across calibrations under 10% on 9 of 10. The miss changed
  sign: 0.5B was under-predicted on all four, by 8-25% (BM −25%, BO −18%)
  ([holdout4-results.md](../validation/holdout4-results.md)).

One passing set of ten is a small sample, and sets 1-3 were each used to choose the next
change. The development-set error of the first version (9% on A-J) against its held-out
error (15% on K-T) is a reminder of how far in-sample numbers can mislead
([holdout-results.md](../validation/holdout-results.md), finding 4).

### 5.2 Extensions that failed their pre-registration

| round | question | bars | result | source |
|---|---|---|---|---|
| `--api-server-count` (18 points) | does a second or fourth API process raise capacity, and can the twin say when? | MAE ≤ 10% and ≥ 15/18 within 15%; direction of a ≥ 10% gain from 1→2 processes on all 6 | 10.7%, 15/18; direction wrong on PD (+7% predicted, +36% measured). **Fail.** | [api-servers-results.md](../validation/api-servers-results.md) |
| bursty arrivals (CV 2, 3; 8 points) | how much capacity does a Poisson test overstate? | ≥ 3/4 scenarios lose ≥ 5% at CV 3; predicted change within ±10 points in ≥ 6/8; MAE ≤ 15% | 1/4 lost (U1, −37%); 4/8; MAE 13.0%. **Two of three bars fail.** | [burst-results.md](../validation/burst-results.md) |
| knob values (7B, 4 points) | does `twin report`'s "what each knob is worth" hold? | direction; size within ±10 points | three right; K3 (TPOT SLO 40→60 ms) +15% predicted, +4% measured. **Both bars fail on K3.** | [knobs-results.md](../validation/knobs-results.md) |

What each failure showed:

- **API servers.** The twin got the direction right on five of six scenarios: the ones it
  said would not gain from a second process did not (within ±8%). But PD (64 in / 256 out),
  which streams the most tokens, gained +35.8% where the twin said +7.2%, and four processes
  were worse than two for the workloads that gained (PA 172 → 144 req/s, PD 114 → 105). The
  likely cause, not yet profiled, is extra API processes competing with the engine process
  for CPU. The extension was not merged ([api-servers-results.md](../validation/api-servers-results.md)).
- **Bursts.** The expected finding was wrong: at the same mean rate, three of four scenarios
  did not lose capacity up to CV 3. The twin was too pessimistic, worst on long fixed prompts
  (U4: −29% predicted, +4% measured). One untested hypothesis is that the twin serialises a
  burst's prefills more than vLLM's chunked prefill does. The report's burst-loss figure is
  now labelled an upper bound ([burst-results.md](../validation/burst-results.md)).
- **Knobs.** The large effect was predicted to within 3 points (shorter prompts: +71%
  predicted, +74% measured). The miss on K3 is a throughput error: the twin's 8.29 req/s is
  above the server's measured closed-loop peak of 8.26 req/s, and with no SLO the twin
  sustains 8.85 req/s, 7% above that peak. The twin's step time at about 100 running
  long-context sequences is too short, and the two-minute calibration takes no point there.
  The report's "best config" (+5.5% predicted, −3% measured) was inside the twin's error, so
  a best config is now shown only when the predicted gain is at least 10%
  ([knobs-results.md](../validation/knobs-results.md)).

### 5.3 `headroom` on live traffic

`kvscope headroom` reads a server's live `/metrics` (rate, arrival CV, lengths, SLO shares
from histograms) and asks the twin how much more of the same traffic fits. Round 1 failed
its bar (3/5 rows, 4 needed): vLLM's TPOT histogram jumps from 25 to 50 ms, and linear
interpolation inside that bucket read 70% of requests under a 40 ms SLO where tune measured
100%. With a lognormal fitted inside each bucket, round 2 passed (4/5). Over both rounds the
verdict (OK / TIGHT / OVER) was right in 10 of 10 runs, and the capacity the twin gave from
live traffic (6.4-7.4 req/s at CV 1) sat below the measured knee (7.6-7.8 req/s)
([headroom-results.md](../validation/headroom-results.md)). This round tests the `/metrics` reading as much
as the twin, so it is not in Figure 1.

### 5.4 Head-to-head with Vidur

Vidur (MLSys 2024) is the most cited simulator of LLM serving. Both comparisons used
Meta-Llama-3-8B-Instruct on vLLM 0.32 defaults, a model family the twin had never been run
on, and committed both simulators' predictions before any measurement
([vidur-prereg.md](../validation/vidur-prereg.md), [rematch/README.md](../validation/rematch/README.md)). Vidur ran at
commit abae7f6 with its shipped A100 80GB profiles (the A800 has the same compute and memory
bandwidth), the Sarathi scheduler with chunk 8192 (vLLM's token budget) and a batch cap of
512, the same length samples, the same arrivals and the same bisection rule
([vidur_compare.py](../validation/vidur_compare.py)).

![Signed error per scenario, kvscope vs Vidur](fig/vidur.svg)

*Figure 2. Signed error of each simulator on the 16 Llama-3-8B scenarios. Round 1 used the
twin before 0.7.0 removed the arrival cost; the rematch used 0.7.0.*

| | round 1 (V1-V8) | | rematch (R1-R8) | |
|---|---|---|---|---|
| | kvscope | Vidur | kvscope 0.7.0 | Vidur |
| mean absolute error | **10.0%** | 13.0% | **10.3%** | 16.4% |
| within 15% | 6/8 | **7/8** | **6/8** | 4/8 |
| closer to the measurement | **6/8** | 2/8 | **6/8** | 2/8 |
| signed bias | 7 of 8 low | | −9.9% | −10.1% |
| inside kvscope's 80% interval | 5/8 | – | 3/8 | – |
| GPU time before the first prediction | 8 min (3 calibrations) | none | same | none |
| time per prediction (same laptop) | ~5 s | 257-328 s (+7 min once) | | |

Sources: [vidur-results.md](../validation/vidur-results.md), [rematch/README.md](../validation/rematch/README.md).

By the pre-registered rule (kvscope "matches or beats" Vidur if its MAE is no worse) kvscope
won both rounds. The errors are structured, and the same way both times:

- **Vidur wins the decode-heavy scenarios**, where output length is at least the prompt
  length: V4 and V8 in round 1, R1 and R3 in the rematch. The twin under-predicts these.
  [twin-bench.md](../validation/twin-bench.md) traced V4 to `ctx_mixed`: without it V4's simulated TPOT
  p50 falls from 28.5 ms to 25.3 ms at 6.84 req/s (measured: 23.0 ms).
- **Vidur misses the prompt-heavy scenarios by about a third**: V5 −37%, R2 −34%, R5 −34%.
  This is consistent with its prefill profiles coming from older kernels than vLLM 0.32's,
  which was named as a known handicap in advance ([vidur-prereg.md](../validation/vidur-prereg.md)).
- **Both err low**, and the twin's errors lean low: 7 of 8 under in round 1. A capacity plan
  from it errs toward too many replicas rather than too few ([vidur-results.md](../validation/vidur-results.md)).

Vidur could do better with profiles taken on this machine, at a GPU setup cost of its own
and with a profiler that needs a forked inference engine ([vidur-results.md](../validation/vidur-results.md),
"Caveats"). Eight scenarios per round, one model, one GPU type: the scores are rough.

### 5.5 Model changes confirmed by pre-registration

Two changes found on the 38-scenario benchmark were adopted only after passing a new,
pre-registered set:

| change | in-sample (38 scenarios) | pre-registered test | decision rule | result | source |
|---|---|---|---|---|---|
| drop the arrival cost | 9.5% → 7.6% | C1-C8 (Llama-3-8B and 0.5B, new): 12.6% → **6.9%**, closer on 7/8 | MAE ≥ 1 point lower and ≤ 12% | adopted in 0.7.0 | [confirm/README.md](../validation/confirm/README.md) |
| per-batch context cost | 7.6% → 7.4% (fresh calibrations) | R1-R8 (rematch truth): flat 5.6% → table **4.5%**, 8/8 within 15% | table MAE lower than flat | adopted for 0.8.0 | [ctxtable/README.md](../validation/ctxtable/README.md) |

Both tests chose scenarios where the variants disagree, so they are informative about the
change but are not a random sample of workloads.

### 5.6 Over time

![Mean absolute error of each pre-registered round](fig/rounds.svg)

*Figure 3. Mean absolute error of each round, in the order run, with the round's own verdict.
Rounds test different things (held-out capacity, extensions, head-to-heads, model changes),
so the bars are not a single series of the same test. The knob round's 7.1% is computed by
`make_figs.py` from [knobs-results.md](../validation/knobs-results.md); that file does not state an MAE.*

The 24 checks of the current model that ship as built-in validation points (set 4's two 7B
points, the burst CV 1 and knob points on 7B, the confirmation set and the rematch) have a
mean absolute error of 7.6%, with 21 of 24 within 15% (`summary(BUILTIN)` in
`src/kvscope/validation.py`). These are mostly 7B and Llama points, and their calibrations
predate the per-batch context cost; the rematch points are scored as predicted.

### 5.7 Prediction intervals

`twin predict`, `report` and `plan` give an 80% interval by split conformal prediction: with
n pre-registered checks, the k-th smallest |log(measured / predicted)|, k = ⌈(n+1)·0.8⌉,
scales the prediction up and down (`interval` in `src/kvscope/validation.py`). If a new
scenario is exchangeable with the checks, it falls inside with probability at least 80%.

| interval built from | tested on | covered | expected | source |
|---|---|---|---|---|
| 18 checks (0.7.0 release notes) | leave-one-out on the same 18 | 15/18 | ≥ 80% | CHANGELOG 0.7.0 |
| built-in checks at the time | Vidur round 1 | 5/8 | ~6/8 | [vidur-results.md](../validation/vidur-results.md) |
| built-in checks at the time | confirmation set (base model) | 4/8 | ~6/8 | [confirm/README.md](../validation/confirm/README.md) |
| 0.7.0 built-in checks (16) | rematch | **3/8** | ~6/8 | [rematch/README.md](../validation/rematch/README.md) |

![Rematch interval coverage](fig/intervals.svg)

*Figure 4. The rematch's 80% intervals (about ±10% at the time) against the measured truth.
All five misses are under-predictions.*

The rematch failure has a specific cause. The calibrations behind it (taken 00:03-00:13 on
2026-12-15) under-predicted seven of eight scenarios, by 9.9% on average. Calibrations of the
same server taken at 12:37, with the same model code, predicted the same eight scenarios with
5.6% mean error and no bias ([rematch/README.md](../validation/rematch/README.md),
[ctxtable/README.md](../validation/ctxtable/README.md)). So most of the miss is a shift that a whole
calibration session shares, and conformal intervals built from per-scenario errors cannot see
it: they assume each new error is exchangeable with past ones, and a session-level shift makes
eight errors move together. Adding the rematch points to the built-in checks widened the
default interval from about ±10% to about ±16% (CHANGELOG, Unreleased; the current factors are
0.857 and 1.167 from `interval(1.0)` over the 24 points). That is a patch, not an explanation.

#### Placeholder: calibration-drift study (being measured)

> **Not yet measured. Do not cite numbers from this subsection.**
>
> Pre-registration: [drift/README.md](../validation/drift/README.md), schedule
> [drift/run_drift.sh](../validation/drift/run_drift.sh). Llama-3-8B on vLLM 0.32, 3 rounds about 2 h 15 min
> apart × 8 sessions (one per GPU, fresh container) × 3 calibrations = 72 calibrations, plus
> an R8 anchor measured on each session's own container. Session bias b_s is the mean over
> R1-R8 of log(prediction / rematch truth); anchor shift a_s = log(session R8 / rematch R8).
>
> - H1: the SD of b_s across sessions is at least 3% (session drift is real at this size).
> - H2: corr(b_s, a_s) > 0.5 (the drift is in the server, not the calibration).
>
> To fill in: SD of b_s (within-round across GPUs, between rounds); correlation with a_s;
> where the 00:03 session (b = −0.103) and the 12:37 session fall; which branch of the
> pre-registered decision applies (advise several sessions and widen intervals in quadrature,
> or state that predictions describe the server as it was when calibrated).

## 6. What did not work

Changes that were tried and dropped, or adopted and later removed. The ones scored on the
38-scenario benchmark are in [twin-bench.md](../validation/twin-bench.md).

### 6.1 Dropping or halving the mixed-step term

V4 alone suggested dropping `ctx_mixed`. Scored on all sets (arrival cost refitted to absorb
it), it helped Llama and hurt everything else:

| variant | h2 | h3 | h4 | llama | all |
|---|---|---|---|---|---|
| base | 10.6% | 8.5% | 9.0% | 9.8% | 9.5% |
| no `ctx_mixed` | 14.4% | 20.6% | 16.8% (max 70%) | **7.6%** | 15.2% |
| half `ctx_mixed` | 9.8% | 9.7% | 10.4% | 8.3% | 9.6% |

Kept: base. This is the case the benchmark gate exists for ([twin-bench.md](../validation/twin-bench.md)).

### 6.2 A convex mixed term

A probe on Llama-3-8B at batch 64 showed that the extra cost a prefill adds to a decode step
does not depend on the prompt's length but grows convexly with the decodes' context: about
1e-7 s per token up to 550 tokens, 2e-7 beyond. Calibration got a batch-64 × 512-token
point and the line was bent between calibrated points. On fresh calibrations the medium
point fell on the old line and nothing changed (MAE 8.3% both ways). An earlier form measured
the medium point against the batch-16 reference, read the batch effect as a context effect,
and was worse (h3 15.9%). Not adopted ([twin-bench.md](../validation/twin-bench.md)).

### 6.3 The arrival cost, and its removal

From 0.5.0 the calibration measured "the extra cost an arrival adds to a busy engine"
(CHANGELOG 0.5.0): open-loop prompts onto 32 busy decodes, and the stall per arrival beyond
its measured prefill, charged to the next step that admits new requests. It was fitted from
one 15-second sample. In held-out set 3 it varied 20× across three 1.5B calibrations (0.07,
0.52 and 1.42 ms), without the predictions following it monotonically
([holdout3-results.md](../validation/holdout3-results.md)). It was large where it mattered: 2.0-2.5 ms on
0.5B and 4-8 ms on Llama-3-8B, about 0 on Qwen-7B. Setting it to zero improved every set on
both batches of calibrations (all 38: 9.5% → 7.6% on the original calibrations, 8.3% → 7.1%
on fresh ones), most on short, high-rate workloads (BO −18% → −3%, V2 −10% → −2%)
([twin-bench.md](../validation/twin-bench.md)). That was found post hoc, after seeing all 38 truths, so it
was adopted only after the pre-registered confirmation in Section 5.5. The stall was probably
absorbing what other terms left out; it is still recorded in calibrations but not used.

### 6.4 Charging context only beyond the decode table's own context

The decode table is measured with about 150 tokens of context per sequence, and the
simulator charges the context cost on each sequence's full context, so in principle those
tokens are counted twice (about 1.3 ms at batch 90). Charging only context beyond
`ctx_short` fixed most of Llama's low bias (MAE 7.3% → 4.8%, signed −3.5% → −1.3%; V4 −16% →
−7%) but pushed 7B and 1.5B Qwen over the truth (BT +5% → +12%, BG +6% → +11%, BK +2% →
+8%), and on fresh calibrations the overall MAE went from 7.1% to 7.5%. Over-prediction is the
costly direction (too few replicas), so it was not adopted ([twin-bench.md](../validation/twin-bench.md)).
The diagnosis that the large-batch decode points and the batch-32 context points disagree
about the cost of context led to the per-batch context cost, which was adopted (Section 5.5).

### 6.5 Other models of the CPU-bound regime

Before the `max(GPU, CPU)` step was adopted, a CPU floor plus dropped arrival and per-token
tokenisation costs moved F from 0% to −23% and H from −10% to +21%
([cpu-regime.md](../validation/cpu-regime.md)). Keeping the CPU-paced decode points in the table, and a
bounded back-pressure model of the API server, each made the development set worse (F to
−18% to −29%) ([diagnosis.md](../validation/diagnosis.md), §4). The API server's real structure is still open:
the server sustained 16k output tokens/s plus 125 arrivals/s in F, which one serial lane at
the measured 42 µs per token could not.

### 6.6 Using the twin to speed up measurement

Starting `tune`'s sweep at the twin's prediction saved no time: the time goes into the rates
near the knee, not into the probe the prediction replaces, and where the prediction was low
(BM, −23%) the guided sweep took longer ([guided-tune.md](../validation/guided-tune.md)). Letting
`autotune` skip changes the twin predicts no gain for was right on every skip that could be
checked, and saved a third of the wall time in one 7B case, but in two other cases it saved
little or the run took longer for reasons unrelated to the twin; three cases, not
pre-registered ([autotune-twin.md](../validation/autotune-twin.md)).

### 6.7 Placeholder: AD and the short-window test (being measured)

> **Not yet measured. Do not cite numbers from this subsection.**
>
> The twin's worst miss on the 38 benchmark scenarios is h2 AD: Qwen2.5-1.5B with KV capped
> at 1024 blocks (16k tokens), 1024/1024 lognormal, SLO 2 s / 60 ms. The twin predicts
> 1.50 req/s, measured truth is 2.04 (−27%), with two independent sets of calibrations. The
> passing windows near 2 req/s were short (17.5 s with 34 arrivals; 36 s with 70 in the
> confirmation), and in the twin a window of 35 requests passes 2.0 req/s 54% of the time.
> The hypothesis is that in KV-bound regimes with heavy-tailed outputs `tune` reports the
> highest lucky pass, so the miss is partly in the truth. Pre-registration:
> [window/README.md](../validation/window/README.md) (`tune --confirm-requests 150`, W1 KV-bound as AD and
> W2 compute-bound control, 4 seeds per arm; twin predictions W1 1.50, W2 28.38 req/s).
>
> To fill in: W1 mean capacity and max/min spread in each arm (H1, H2); W2 capacity
> difference and wall-time ratio (H3); whether `--confirm-requests 150` becomes the default;
> whether AD's miss is explained or stays unexplained.

## 7. Limits and threats to validity

- **One GPU type, one engine version.** Every measurement is on A800-SXM4-80GB with vLLM
  0.32.0. The calibration is meant to transfer to other hardware by being re-run, but no
  other GPU has been tested. A new vLLM scheduler may break the simulated one.
- **Few models, one GPU per server.** Qwen2.5 0.5B, 1.5B and 7B and Llama-3-8B. No tensor or
  pipeline parallelism, no MoE, no quantised models.
- **Synthetic lengths.** Fixed or lognormal prompt and output lengths with no shared prefixes,
  and `ignore_eos`. Real traffic has prefix reuse, natural stop lengths and length
  correlations; `tune --dataset` and `--trace` can measure such traffic, but no
  pre-registered round has scored the twin on it.
- **Calibration-session drift.** A whole session can sit about 10% off (Section 5.7). Until
  the drift study is scored it is not known whether that is calibration noise or the server
  itself, and intervals built from per-scenario errors under-state it.
- **Small rounds.** Most rounds have 8-10 scenarios. One passing held-out set of ten is
  thin evidence; the 106 points of Figure 1 mix model versions.
- **Scenario selection.** Several rounds chose scenarios where the twin was expected to be
  weak or where two variants disagree. That makes them harder than average, but it also
  means they are not a random sample of workloads.
- **The truth is a measurement too.** `tune` has its own resolution limits near the cliff, and
  three bugs found during validation (re-bisection after a failed confirmation, prefix-cache
  replay in confirmation runs, the single-process client) changed earlier truths. Each fix was
  applied to the tool, not to a round's numbers after the fact, and is documented where it
  happened ([holdout-results.md](../validation/holdout-results.md), [api-servers-results.md](../validation/api-servers-results.md),
  CHANGELOG 0.5.0 and 0.6.1). Section 6.7 tests one more.
- **Researcher degrees of freedom between rounds.** Every failed set was used to choose the
  next change. Pre-registration protects each round, not the sequence; the benchmark gate and
  confirmation rounds (Sections 4.3, 5.5) are the guard against fitting the sequence.
- **Same author, same lab.** All rounds were designed, run and scored by the kvscope author.
  The scripts and raw reports needed to re-score them are in the repository; independent
  replication on other hardware would be the strongest check, and `kvscope validate` exists
  for it.

## 8. Related work

Summarised from [docs/related-work.md](../related-work.md), a literature pass in December 2026
whose numbers for other tools come from their papers, not from re-running them (except Vidur,
which was run here).

- **Load generators** (`vllm bench serve`, GuideLLM, NVIDIA AIPerf, Etalon) answer what one
  server does under one load, at GPU time per question. `tune` is one of these; it adds
  adaptive batch-means windows, a steady-state check, a confirmation run and bottleneck
  attribution. Its SLO goodput follows DistServe and AIPerf.
- **White-box simulators** (Vidur, LLMServingSim 2.0, ROSS, ServeCast, GAUSS, KernelSight-LM)
  predict configurations and hardware not yet deployed, from per-operator or per-kernel
  profiles, architecture inputs and microbenchmarks. Vidur and ROSS report under 5-6% median
  error on their own evaluation sets. They cover multi-GPU parallelism, disaggregation and
  routing, which the twin does not. The twin differs in being calibrated black-box from a
  live endpoint, which ties it to the calibrated server but tracks kernel and engine changes
  for free; Section 5.4 shows what that is worth on one server. Other evaluations also report
  large Vidur errors on vLLM, partly from its scheduler differing from vLLM v1's (Frontier,
  BLIS; [vidur-results.md](../validation/vidur-results.md)).
- **Online and queueing models** (approximate queueing models for SLO-driven autoscaling,
  Chiron) fit a model per model-accelerator pair from live latency samples to decide when to
  scale. `headroom` sits closest to these.
- **Bursty traffic.** Production traffic has inter-arrival CV above 1 (BurstGPT, ServeGen),
  and scheduling papers (Apt-Serve, Chiron) evaluate with Gamma arrivals. Section 5.2's
  burst round found that on these servers and SLOs a Poisson test did not overstate capacity
  in three of four scenarios.
- **Pre-registration.** We know of no LLM-serving simulator paper that commits predictions
  before measuring ([docs/related-work.md](../related-work.md)). Here its main effect was
  that six of the eleven rounds in Figure 3 failed in public, and those failures are what the
  diagnoses in Sections 5 and 6 were built on.

## Reproducing

```bash
python docs/report/make_figs.py
```

regenerates the four figures and prints each round's recomputed mean error next to the value
its result file states. Re-scoring the twin on the 38 benchmark scenarios needs the
calibrations and truth reports named in [twin_bench.py](../validation/twin_bench.py) (`TWIN_DATA`). A new
pre-registered check on your own server is `kvscope validate plan`, then `validate run`, then
`validate score`.
