# Pre-registration: does a real vLLM server trap after a surge? (2026-12-14)

Committed before any run. Qwen2.5-7B-Instruct, one A800 per run, vLLM v0.32.0 with prefix
caching (default), KV cache limited with `--num-gpu-blocks-override` (16-token blocks).
`kvscope agent` with its defaults: 2000-token shared prefix, +400 tokens and 200 out per
turn, ~8 turns, 2 s between turns; 120 s steady, 60 s surge, 180 s steady; SLO TTFT 2 s,
TPOT 100 ms.

| key | KV blocks (tokens) | sessions/s | surge |
|---|---|---|---|
| T1 | 4000 (64k) | 0.5 | x3 |
| T2 | 4000 (64k) | 0.5 | none (control) |
| T3 | 4000 (64k) | 0.8 | x3 |
| T4 | 4000 (64k) | 0.8 | none (control) |
| T5 | 16000 (256k) | 0.5 | x3 |
| T6 | 16000 (256k) | 0.5 | none (control) |
| T7 | 16000 (256k) | 0.8 | x3 |
| T8 | 16000 (256k) | 0.8 | none (control) |

**Hypotheses.**
1. At least one small-cache surge run (T1, T3) ends TRAPPED while its no-surge control (T2,
   T4) does not (only runs whose control is not INCONCLUSIVE count).
2. No large-cache run (T5-T8) ends TRAPPED.
3. Every control whose steady phase passed ends RECOVERED (the test raises no false alarm).

If 1 fails, the fake-engine trap did not carry over to vLLM at these settings: we report it
that way and do not tune the settings until one traps. Results go in agent-trap-results.md.
