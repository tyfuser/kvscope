"""Reproduce a prefix-cache trap without a GPU: the fake engine (tests/fake_engine.py) with
an LRU prefix cache, and `kvscope agent`'s surge-recovery test against it.

    python docs/validation/trap_demo.py BLOCKS PREFILL_S_PER_TOKEN BATCH_CAP SESSION_RATE [SURGE]
    python docs/validation/trap_demo.py 600 0.0004 4 1.0 3     # trapped
    python docs/validation/trap_demo.py 600 0.0004 4 1.0 1     # control: no surge, fine
    python docs/validation/trap_demo.py 3000 0.0004 4 1.0 3    # control: 5x cache, recovers
"""

import sys
import os

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "..", "src"), os.path.join(here, "..", "..", "tests")]
from fake_engine import FakeEngine, start_fake
from kvscope.agent import SessionSpec, run_surge_test, format_surge

blocks, pf, cap, rate = [float(x) for x in sys.argv[1:5]]
eng = FakeEngine(cap=int(cap), step_s=0.004, kv_blocks=int(blocks), prefill_s_per_token=pf)
srv, url = start_fake(eng)
spec = SessionSpec(system_len=160, turn_len=96, output_len=16, turns=12, think=0.5, max_context=4000)
rep = run_surge_test(
    url,
    spec,
    session_rate=rate,
    surge=float(sys.argv[5]) if len(sys.argv) > 5 else 3.0,
    durations=(20, 8, 30),
    slo_ttft=0.5,
    slo_tpot=0.05,
    window_s=5,
)
print(format_surge(rep))
print(
    [(round(w.t0), w.attainment and round(w.attainment, 2), w.hit_rate and round(w.hit_rate, 2)) for w in rep.timeline]
)
srv.shutdown()
