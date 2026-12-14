# Pre-registration 2: confirm the trap with the built-in control (2026-12-14)

Committed after [agent-trap-results.md](agent-trap-results.md), before these runs. Same
model, image and session shape. `kvscope agent` with its new built-in control (control run,
then surge run, same seed), 120/60/180 s, x3 surge, fresh server per row.

| key | KV blocks | sessions/s | seed | expected verdict |
|---|---|---|---|---|
| C1 | 16000 | 0.8 | 1 | TRAPPED |
| C2 | 16000 | 0.8 | 2 | TRAPPED |
| C3 | 4000 | 0.5 | 1 | OVERLOADED |

Pass: all three verdicts as expected. If C1 or C2 reads RECOVERED, the T7 trap does not
replicate across seeds and we say the trap is seed-dependent at this load.
