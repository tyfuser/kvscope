"""`kvscope exporter`: kvscope's diagnosis as Prometheus metrics, for Grafana and alerting.

The engine's /metrics has raw counters; this serves what kvscope derives from them, scraped
every `interval` seconds: the prefix hit rate over the last interval (not since start),
preemptions per second, a status, the prefix-cache trap flag (scraper.detect_trap), and
speculative-decoding acceptance. Alert on `kvscope_trap == 1` or `kvscope_status{status="PREEMPTING"} == 1`.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from kvscope.scraper import KVMetricsSnapshot, MetricsScraper

_STATUSES = ("IDLE", "HEALTHY", "QUEUEING", "PREEMPTING")


def render(snap: Optional[KVMetricsSnapshot], up: bool) -> str:
    lines = [
        "# HELP kvscope_up 1 if the last scrape of the engine succeeded.",
        "# TYPE kvscope_up gauge",
        f"kvscope_up {1 if up else 0}",
    ]
    if snap is None:
        return "\n".join(lines) + "\n"

    def g(name: str, value: Optional[float], help_: str) -> None:
        if value is None:
            return
        lines.extend([f"# HELP {name} {help_}", f"# TYPE {name} gauge", f"{name} {value:.6g}"])

    g("kvscope_kv_cache_usage", snap.kv_cache_usage, "KV cache usage, 0-1.")
    g("kvscope_prefix_cache_hit_rate", snap.prefix_cache_hit_rate, "Prefix cache hit rate over the last interval.")
    g("kvscope_requests_running", snap.requests_running, "Requests running.")
    g("kvscope_requests_waiting", snap.requests_waiting, "Requests waiting.")
    g("kvscope_preemptions_per_second", snap.preemptions_per_sec, "Preemptions per second (windowed).")
    trap = any(h["text"].startswith("Possible prefix-cache trap") for h in snap.hints)
    g("kvscope_trap", 1.0 if trap else 0.0, "1 while the prefix-cache trap signature holds (kvscope agent).")
    g("kvscope_spec_decode_acceptance", snap.kv_tiers.get("spec_acceptance"), "Draft tokens accepted, 0-1.")
    lines += ["# HELP kvscope_status Engine status from kvscope's classifier.", "# TYPE kvscope_status gauge"]
    lines += [f'kvscope_status{{status="{s}"}} {1 if snap.status == s else 0}' for s in _STATUSES]
    lines += ["# HELP kvscope_findings Findings by level.", "# TYPE kvscope_findings gauge"]
    for level in ("bad", "warn", "info"):
        lines.append(f'kvscope_findings{{level="{level}"}} {sum(1 for h in snap.hints if h["level"] == level)}')
    return "\n".join(lines) + "\n"


class Exporter:
    def __init__(self, engine_url: str, interval: float = 5.0):
        self.scraper = MetricsScraper(engine_url)
        self.interval = interval
        self.snap: Optional[KVMetricsSnapshot] = None
        self.up = False
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def poll_once(self) -> None:
        try:
            snap = self.scraper.scrape()
            with self.lock:
                self.snap, self.up = snap, True
        except Exception:  # keep serving; kvscope_up says the engine is unreachable
            with self.lock:
                self.up = False
        # keep ten minutes of history for the trap detector's lookback
        cut = time.time() - 600
        self.scraper.history[:] = [h for h in self.scraper.history if h.timestamp >= cut]

    def run(self) -> None:
        while not self.stop.is_set():
            self.poll_once()
            self.stop.wait(self.interval)

    def text(self) -> str:
        with self.lock:
            return render(self.snap, self.up)


def serve(exporter: Exporter, host: str = "0.0.0.0", port: int = 9400) -> ThreadingHTTPServer:  # nosec B104
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: D401
            pass

        def do_GET(self):
            if self.path.split("?")[0] != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            body = exporter.text().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=exporter.run, daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
