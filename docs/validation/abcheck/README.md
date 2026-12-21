# Pre-registration: does `kvscope ab` call differences that are not there, and find ones that are? (2026-12-21)

**Why.** `kvscope ab` and `kvscope tune --baseline` decide whether a change moved capacity. Neither
has been checked against measurement ([../STATUS.md](../STATUS.md)).
- `ab` runs each side twice (A B B A). It calls a difference only when the means differ by more
  than the larger run-to-run spread (at least 5%) and the two sides' runs do not overlap.
- `tune --baseline` fails a CI job when the rate drops by more than 10%.

Two things have to be measured:
- how often an unchanged server is called different;
- how often a real change is found.

**Setup.** RTX PRO 5000, Qwen2.5-7B-Instruct, vLLM 0.32.0, default flags, as in engconfirm5.
Workload: 1024 in / 256 out tokens (lognormal), TTFT ≤ 1 s, TPOT ≤ 40 ms. [run.sh](run.sh) starts
once engconfirm5 has finished on this host and the GPU has been idle for 10 minutes. It runs
eight `kvscope ab --repeats 2` jobs, each with its own seed, in this order:

| Key | A | B | What it tests |
|---|---|---|---|
| AA1-AA4 | default | default, the same command | false calls |
| BIG1, BIG2 | default | `--max-num-seqs 24` | a large real change |
| SMALL1, SMALL2 | default | `--max-num-seqs 48` | a small real change |

The order is AA1, BIG1, AA2, SMALL1, AA3, BIG2, AA4, SMALL2. A job that saw blender is redone
(at most 2 tries).

**What the twin expects** (engconfirm4's Qwen2.5-7B calibration on this GPU):
- default 5.75 req/s;
- `--max-num-seqs 24`: 3.58 (−38%);
- `--max-num-seqs 48`: 5.28 (−8%).

**Criteria, fixed now** ([score.py](score.py)):
- **C1 (false calls):** at most 1 of the 4 A/A jobs calls a difference.
- **C2 (finds a large change):** both BIG jobs say B is worse.
- **C3 (CI gate false alarms):** among pairs of default-config tunes from the same job (6 pairs
  per A/A job, 1 per other job, 28 in all), at most 10% differ by more than 10%. That is the
  `--baseline` gate's default tolerance.

**Reported, no bar:**
- the SMALL verdicts (−8% is close to the threshold, so either answer is plausible);
- the measured changes against the twin's −38% and −8%.

**What changes.**
- **C1 or C3 fails:** the noise floor (5%) or the gate's default tolerance (10%) is raised to what
  the data needs, and the README says so.
- **C2 fails:** the README says what size of change `ab --repeats 2` can find.
- **All pass:** the README states the false-call rate and the detection result next to `ab`.

**Expectation.** C1 and C2 pass. C3 is at risk: one 7B tune moves 3-10% between seeds, so a
few of the 28 pairs may differ by over 10%. The SMALL jobs most likely say no clear difference.
About 32 tunes, roughly 6-8 hours.
