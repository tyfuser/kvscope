import sys

import pytest

from kvscope.ab import decide, format_ab, run_ab
from kvscope.tune import TuneConfig, TuneReport, Workload


@pytest.mark.parametrize(
    "a,b,verdict",
    [
        ([5.0, 5.2], [6.0, 6.2], "b_better"),
        ([5.0, 5.2], [4.0, 4.1], "a_better"),
        ([5.0, 5.2], [5.1, 5.3], "no_difference"),
        ([5.0, 6.0], [5.5, 7.0], "no_difference"),  # +14% mean, but the runs overlap
        ([5.0], [5.4], "no_difference"),  # one run each: 8% is inside the assumed 10% spread
        ([5.0], [], "failed"),
    ],
)
def test_decide(a, b, verdict):
    assert decide(a, b).verdict == verdict


def test_run_ab_alternates_sides_and_starts_each_server(tmp_path):
    order = []
    server = [sys.executable, "-c", "import http.server as h; h.test(port=PORT, bind='127.0.0.1')"]

    def cmd(port):
        return [s.replace("PORT", str(port)) for s in server] + ["--port", str(port)]

    rates = {38123: [5.0, 5.1], 38124: [6.0, 6.2]}

    def measure(url, i):
        port = int(url.rsplit(":", 1)[1])
        order.append(port)
        r = TuneReport("t", "m", "vllm", "", "w", TuneConfig())
        r.max_sustainable_rate = rates[port][i]
        return r

    import kvscope.autotune as at

    orig = at.ServerProcess.wait_ready
    at.ServerProcess.wait_ready = lambda self: 0.0  # the stub server has no /v1/models
    try:
        res = run_ab(cmd(38123), cmd(38124), Workload(), TuneConfig(), repeats=2, log_dir=tmp_path, measure=measure)
    finally:
        at.ServerProcess.wait_ready = orig
    assert order == [38123, 38124, 38124, 38123]
    assert res.verdict == "b_better" and res.change == pytest.approx(6.1 / 5.05 - 1)
    assert "B IS BETTER" in format_ab(res)
