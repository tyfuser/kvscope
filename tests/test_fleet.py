import json
import urllib.parse

from kvscope.fleet import assess_fleet, fleet_headroom, format_fleet, promql_selector
from kvscope.headroom import assess


def _prom(rates, t0=1000.0, step=15.0, n=21):
    """A Prometheus query_range answer: per pod, counters of `rate` req/s of 500 in / 100 out
    tokens, all within the SLOs, and a restart (counters back to 0) on pod-c if present."""
    result = []

    def put(pod, name, labels, f):
        pts = [[t0 + i * step, str(f(i * step))] for i in range(n)]
        result.append({"metric": {"__name__": name, "pod": pod, **labels}, "values": pts})

    for pod, r in rates.items():

        def c(per, r=r, pod=pod):
            return lambda t: per * r * (t - 150 if pod == "pod-c" and t >= 150 else t)

        for h, mean in (("vllm:request_prompt_tokens", 500), ("vllm:request_generation_tokens", 100),
                        ("vllm:time_to_first_token_seconds", 0.2),
                        ("vllm:request_time_per_output_token_seconds", 0.02)):  # fmt: skip
            put(pod, h + "_count", {}, c(1))
            put(pod, h + "_sum", {}, c(mean))
            put(pod, h + "_bucket", {"le": str(mean * 1.5)}, c(1))
            put(pod, h + "_bucket", {"le": "+Inf"}, c(1))
        put(pod, "vllm:request_success_total", {}, c(1))
        put(pod, "vllm:num_requests_running", {}, lambda t: 3.0)
    return {"status": "success", "data": {"resultType": "matrix", "result": result}}


class _Cap:
    def __init__(self, cap):
        self.cap = cap

    def assess(self, w):
        return assess(w, self.cap, (0.8 * self.cap, 1.2 * self.cap), 1.0, 0.05)


def test_fleet_headroom_reads_each_replica_and_sizes_the_fleet():
    seen = []

    def fetch(url):
        seen.append(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query))
        return _prom({"pod-a": 1.5, "pod-b": 4.6})

    f = fleet_headroom("http://prom:9090", 'model_name="m"', "pod", 300, 15, _Cap(5.0), 1.0, 0.05,
                       keep=0.2, now=1300.0, fetch=fetch)  # fmt: skip
    q = seen[0]
    assert 'model_name="m"' in q["query"][0] and q["start"] == ["1000.000"] and q["step"] == ["15"]
    a, b = f.replicas["pod-a"], f.replicas["pod-b"]
    assert abs(a.workload.rate - 1.5) < 0.05 and abs(b.workload.rate - 4.6) < 0.05
    assert abs(a.workload.input_len - 500) < 1 and a.workload.ttft_ok == 1.0
    assert a.verdict == "ok" and b.verdict == "tight"
    assert abs(f.capacity - 10.0) < 1e-9 and f.interval_80 == (8.0, 12.0)
    assert f.verdict == "ok" and abs(f.headroom - 0.39) < 0.01
    assert f.needed == 2 and f.needed_high == 2  # 6.1 / (5 * 0.8) and 6.1 / (4 * 0.8) both round up to 2
    assert any("unevenly" in n and "pod-b" in n for n in f.notes)
    text = format_fleet(f)
    assert "fleet of 2 replicas" in text and "2 needed" in text
    json.dumps(f.to_dict())


def test_idle_replica_still_counts_and_a_restart_reads_as_less_traffic():
    def fetch(url):
        return _prom({"pod-a": 3.0, "pod-b": 0.0, "pod-c": 3.0})

    f = fleet_headroom("http://prom", "", "pod", 300, 15, _Cap(5.0), 1.0, 0.05, now=1300.0, fetch=fetch)
    assert f.replicas["pod-b"].verdict == "idle" and abs(f.capacity - 15.0) < 1e-9
    assert f.replicas["pod-c"].workload.rate < 3.0  # counters reset halfway: never more than the truth


def test_fleet_verdicts_and_selector():
    assert promql_selector('{a="b"}').endswith(',a="b"}') and promql_selector("").startswith("{__name__=~")
    assert assess_fleet({}).verdict == "unknown"


def test_cli_fleet_headroom(tmp_path, monkeypatch, capsys):
    import kvscope.fleet as fl
    from kvscope.cli import main

    monkeypatch.setattr(fl, "fetch_json", lambda url, timeout=10.0: _prom({"pod-a": 2.0}))
    rc = main(["headroom", "--prometheus", "http://prom:9090", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["replicas"] == 1 and out["verdict"] == "unknown"  # no --twin: no capacity
    assert main(["headroom", "--prometheus", "http://prom:9090", "--by", "nope"]) == 1


def test_fleet_exporter_metrics_for_keda():
    from kvscope.fleet import FleetExporter

    cap = _Cap(5.0)
    cap.slo_ttft, cap.slo_tpot = 1.0, 0.05
    e = FleetExporter("http://prom", "", "pod", cap)
    e.poll_once(fetch=lambda url: _prom({"pod-a": 1.5, "pod-b": 4.6}))
    text = e.text()
    assert "kvscope_up 1" in text and "kvscope_fleet_replicas_needed 2" in text
    assert 'kvscope_replica_headroom{replica="pod-b"}' in text and "kvscope_fleet_headroom 0.39" in text
    assert e.state()["fleet"]["replicas"] == 2

    def down(url):
        raise OSError("connection refused")

    e.poll_once(fetch=down)
    assert "kvscope_up 0" in e.text() and "refused" in e.state()["error"]
