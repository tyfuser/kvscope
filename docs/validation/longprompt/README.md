# Why the twin "over-predicted" Qwen2.5-7B on long prompts on the RTX 5880 (2026-12-20)

**Question.** In [engconfirm3](../engconfirm3/README.md), plan A over-predicted two 5880
Qwen2.5-7B scenarios with long prompts and short outputs:
- E2 (1664-token lognormal prompts, 192 outputs): +22.6%;
- E4 (2048 fixed, 160): +18.2%.

The same pattern appeared in engconfirm2's D2, which turned out to be a bad truth
([noise](../noise/README.md)).

**Per-step costs are right.** [stream.py](stream.py) sends E4-like load (2079-token prompts, 160
outputs, random token ids, so no prefix-cache hits). It records every streamed token's arrival.
Tokens of one engine step reach the client together, so the steps can be rebuilt from the
streams ([analyse.py](analyse.py); data in `5880/`). Against the night's calibration:

| Step | Measured | Twin |
|---|---|---|
| Pure decode, batch 3-13 | 16.6-18.7 ms | 16.6-18.3 ms |
| Full 2048-token prefill chunk + 3-15 decodes | 306-332 ms (p90) | about 300-320 ms |

**The twin's attainment curve matches a direct measurement.** E4 lengths, 150 s per rate,
attainment under TTFT ≤ 2 s and TPOT ≤ 55 ms:

| Rate (req/s) | Twin | stream.py 14:20 | stream.py 15:20 | Night truth run (tune) |
|---|---|---|---|---|
| 1.44 | 0.94 | 0.98 | 0.94 | 0.87 |
| 1.68 | 0.87 | 0.86 | 0.75 | 0.77 |
| 1.86 | 0.70 | 0.58 | – | 0.31 |

**The truths move by a lot between sessions.** The same `kvscope validate run` command as the
night run, repeated in the afternoon on a fresh server ([probe2.sh](probe2.sh), `5880/p2/`):

| Scenario | Night truth | Afternoon truth | Plan A | A vs mean of both |
|---|---|---|---|---|
| E4 | 1.38 | 1.52 | 1.63 | +12.3% |
| E2 | 1.48 | 1.95 | 1.82 | +5.9% |

**Why these scenarios are noisy.** Every arrival brings a ~300 ms prefill step. The share of
requests whose TPOT goes past 55 ms depends on how many of those steps land inside a 3-5 s
request lifetime: a Poisson count.
- Attainment therefore falls slowly with rate: about 0.3 per req/s around the 90% target.
- Binomial noise alone on 130 requests (±0.03) moves the capacity by about ±6%. Session-to-session
  differences on this vGPU host add to that: 10-30% on E2/E4/D2.
- E8 (900-token prompts, 900 outputs) has a steep curve, and its truth and prediction agree
  within 4%.

**Conclusion.**
- No twin defect found. Both its step costs and its attainment curve agree with direct
  measurement within the noise.
- The 5880's miss in engconfirm3 (10.2%) is mostly truth noise on two flat-curve scenarios.
  Post-hoc, with the mean of both truth runs for E2 and E4, it would be 8.7%. engconfirm3's
  score stands as pre-registered.
- The twin does look slightly optimistic at the highest rates (1.86: 0.70 against 0.58), and a
  full chunk costs it about 3% less than measured. That is within the noise; nothing changed.

**What it means for validation.** One truth run is not enough where the attainment curve is
flat. Such a scenario needs several runs, or a truth defined by fitting the curve rather than
from one crossing. The twin can tell beforehand which scenarios are flat: its own attainment
curve shows it.

## Follow-up: soft capacities are flagged and measured more often

`capacity_sensitivity` (twin.py) measures how far the capacity moves, as a fraction of it, when
attainment moves by 0.05. It comes from the slope of the twin's own attainment over 0.85-1.15x
the predicted capacity (3 seeds). At 5% or more a capacity is called **soft**.

On the 63 scored engconfirm2/3 scenarios ([soft_survey.py](soft_survey.py),
[soft_survey.txt](soft_survey.txt); post-hoc):
- 16 are soft; plan A missed them by 13.4% on average, the rest by 9.0%.
- The soft ones are mostly the 5880's Llama-3-8B and Qwen2.5-7B scenarios with long prompts.
  These include E2 (7.1%), E4 (7.5%) and engconfirm2's D2 (5.4%), the three whose truths moved
  between runs.

**What uses it:**
- `kvscope validate plan` writes `sensitivity` and `soft` per scenario.
- `validate run` measures a soft scenario at least 4 times (`--soft-runs`), adding seeds. The
  truth is the mean, as with any several seeds.
- The scorecard marks soft rows.
- `twin predict` and `twin report` add a "Soft limit" note.
