# Why the twin over-predicts on the RTX 5880 Ada (2026-12-21)

**Question.** In [engconfirm4](../engconfirm4/README.md) the 5880 was over-predicted by +8.5% on
average. All five truths outside the interval were over-predictions, including steep,
short-prompt scenarios (Llama-3-8B F7 +19%, Qwen2.5-1.5B F1 +17% and F7 +16%). Earlier, flat
long-prompt scenarios had been explained as truth noise ([../longprompt](../longprompt/README.md)).
That does not cover these.

## 1. Pure decode steps: right, no drift

Every truth run starts with a closed-loop probe at concurrency 1-256. At concurrency 1-8 the
measured TPOT is within 0-2% of the twin's decode step on both GPUs, in every run from 19:09 to
08:52. The decode speed did not drift during the night. The gap opens only under load, where
steps also prefill new prompts.

## 2. Near the knee, real steps grow faster than the twin's

Simulating each measured sweep rate in the twin: below the knee, TTFT and TPOT agree. At the
knee, the measured number of running requests and the TPOT jump. Llama-3-8B F3 at 3.81 req/s ran
83 requests at 39.7 ms TPOT; the twin had 48 requests at 25.3 ms.

## 3. Direct measurement: the mixed steps

[probe.sh](probe.sh) sends F7's load (176-token prompts, 160 outputs) open-loop at three rates per
model. It uses the same server flags as the truth runs and records every streamed token.
[analyse.py](analyse.py) rebuilds the engine steps from the token times and prices each step with
the night's calibrations. Blender was not running. Data: `5880/`, `pro5000/` (Llama-3-8B token streams, gzipped). All analysed runs, including the Qwen2.5-1.5B ones, are in [steps.txt](steps.txt); those raw streams (6-9 MB each) are not kept.

Llama-3-8B, means per step:

| GPU, rate | Decode batch | Pure decode, measured / twin | Prefill steps: extra over decode, measured / twin |
|---|---|---|---|
| 5880, 4.2 req/s | 14 | 18.8 / 18.1 ms | 17.9 / 23.3 ms |
| 5880, 5.6 | 20 | 19.5 / 18.5 | 25.2 / 24.3 |
| 5880, 7.0 | 29 | 20.5 / 19.3 | **34.2 / 26.7** |
| PRO 5000, 14.6 | 44 | 15.3 / 15.5 | 13.9 / 11.8 |
| PRO 5000, 18 | 64 | 16.2 / 16.2 | 16.9 / 13.8 |
| PRO 5000, 20.4 | 84 | 17.7 / 17.5 | 20.9 / 16.6 |

Qwen2.5-1.5B on the 5880 at 43 req/s:
- pure decode 5.5 ms against the twin's 5.1;
- prefill steps' extra 6.4 ms against 3.7.

**Two findings.**
- **Prefill steps:** the cost of a step that also prefills grows with the decode batch much
  faster than the twin has it. On the 5880 that is about 1 ms per decoding sequence; the twin
  makes it nearly flat.
- **Pure decode:** on the 5880, pure decode under load is 4-8% above the decode table. On the
  PRO 5000 it is within 1%.

Both make the real system reach its knee at a lower rate than the twin.

## 4. The calibration already measures that growth

Calibration step 4 times one prefill injected into a decode batch of 16 and of 64. The twin's
prefill table uses only the cheaper point (batch 16): it assumed the prefill cost hardly depends
on the batch, which held on the A800. The slope between the two points is stable across every
calibration in the repo:

| GPU | Llama-3-8B / Qwen2.5-7B, 260-290-token prompt | Qwen2.5-1.5B |
|---|---|---|
| RTX 5880 Ada | 0.34-0.50 ms per extra sequence | 0.01-0.03 |
| RTX PRO 5000 | 0.14-0.20 | about 0 |
| RTX 5090 | 0.10-0.13 | about 0 |
| A800 | about 0 | – |

On the 5880's Llama-3-8B, step 6 (mixed steps at batch 32 and 128) has only its batch-32 sample.
The batch-128 one is skipped by the KV-cache guard. So the batch-growth table that partly covers
this on the other targets is empty there.

## 5. A fix, backtested: helps the 5880, hurts the PRO 5000

`TwinModel.mix_seq_table` (`KVSCOPE_MIX_SEQ=1`):
- **What it charges:** a step that prefills is charged the batch-16-to-64 slope per decoding
  sequence beyond 16.
- **How it is fitted:** prompt lengths up to one chunk only. A length whose batch-64 gap is more
  than 3x the batch-16 one is dropped: on the 0.5B that gap is API delivery, not engine time.
- **Interplay with the other terms:** `ctx_mixed` and the step-6 table take that part off before
  fitting.

[backtest.py](backtest.py) re-predicts all 156 truths whose calibrations are in the repo
(output: [backtest_output.txt](backtest_output.txt)):

| | Off (now) | On |
|---|---|---|
| All 156 | 8.5%, bias +2.7% | **7.9%**, bias +0.6% |
| RTX 5880 Ada (48) | 10.7%, +6.7% | **9.4%**, +5.1% |
| RTX 5090 (16) | 9.6%, +6.0% | **6.7%**, +2.1% |
| RTX PRO 5000 (48) | **8.0%**, +1.0% | 8.8%, −2.5% |
| engconfirm4 5880 (16) | 9.3% | 7.1% |
| engconfirm4 PRO 5000 (16) | 5.0% | 5.6% |
| A800 rounds | within 1.2 points, mostly a little better | |

Llama-3-8B on the PRO 5000 gets worse in all three of its rounds (5.0 → 6.5%, 6.9 → 10.7%,
5.5 → 7.6%). That matches section 3, where the slope overshoots the PRO 5000's prefill steps
(27.1 ms charged against 20.9 measured at batch 84). On the 5880 the same slope is below what the
probe measured.

**Decision: off by default.** It is fitted after the fact, and its sign is right on two GPUs and
wrong on one. Turning it on needs a pre-registered round.

**Still open:**
- Why the batch-16-to-64 slope in calibration differs from the serving slope, by different
  factors on the two GPUs (5880: 0.45 against about 1 ms per sequence; PRO 5000: 0.19 against
  about 0.1).
- The 5880's 4-8% pure-decode gap under load.
