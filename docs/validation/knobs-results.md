# Results: what each knob is worth, 7B (2026-12-14)

Pre-registration: [knobs-prereg.md](knobs-prereg.md), committed before these runs. 8 runs on
A800s, two seeds each; K0 is burst U1 at CV 1 (7.10 req/s, both seeds).

| key | change | predicted | measured (seeds) | measured change | predicted change | bar 1 | bar 2 |
|---|---|---|---|---|---|---|---|
| K1 | `--max-num-seqs 256` | 7.61 | 6.89 (6.87, 6.91) | **-3.0%** | +5.5% | ✓ (±5%) | ✓ (8.5 pts) |
| K2 | prompts 512 | 12.35 | 12.34 (12.63, 12.04) | **+73.8%** | +71.1% | ✓ | ✓ (2.7 pts) |
| K3 | TPOT SLO 60 ms | 8.29 | 7.38 (6.97, 7.79) | **+3.9%** | +14.8% | ✗ (needs ≥ +5%) | ✗ (10.9 pts) |
| K4 | `--max-num-batched-tokens 4096` | 7.22 | 6.83 (6.69, 6.96) | **-3.8%** | +0% | ✓ (±5%) | ✓ (3.8 pts) |

**Both bars fail on one knob, K3.** The other three are right in direction and within 10
points: the large effect (shorter prompts, +74%) is predicted to within 3 points, and the
"no gain" calls hold.

**K3: looser TPOT buys little because the server is near its throughput ceiling.** At 7.13 and
7.95 req/s the runs fail on TPOT with 89 and 132 sequences running: past about 7.5 req/s the
running set grows without bound whatever the SLO. Closed loop, this server peaks at 8.26 req/s
(autotune-twin.md, case A). The twin's 8.29 for K3 is above that peak, which no open-loop
capacity can be. We checked whether capping predictions at the twin's own saturated throughput
would help: it would not. With no SLO at all the twin sustains 8.85 req/s here (median of
three calibrations), 7% above the measured closed-loop peak, so the cap never binds. The
error is in the twin's throughput at about 100 running long-context sequences, not in a
missing guard; fixing it needs calibration points at that batch size and context, which the
two-minute calibration does not take today.

**K1: the report's "best config" was noise.** It predicted +5.5% for a smaller batch cap;
measured -3%. A 5% gain is inside the twin's error (9% mean on held-out set 4). The report
now calls a best config a win only when it predicts at least 10% (`MIN_CLEAR_GAIN`).
