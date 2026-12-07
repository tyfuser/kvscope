"""Zero-dependency HTTP reverse proxy ("Wireshark for KV Prefix Cache").

Intercepts POST /v1/chat/completions, maintains a ring buffer of recent prompts,
runs prefix-xray against the previous prompt to detect exact byte/token divergence
and estimated TTFT waste, logs diagnostics, and serves live JSON stats at GET /kvscope/stats.
"""

from __future__ import annotations

import collections
import http.client
import http.server
import json
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional, TextIO, Tuple, Union

from kvscope.prefix_xray import analyze_prompts
from kvscope.scraper import validate_http_url

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


@dataclass
class ProxyState:
    upstream_url: str
    ring_size: int = 64
    model_params_b: float = 70.0
    prefill_tok_per_sec: float = 4000.0
    log_stream: Optional[TextIO] = field(default_factory=lambda: sys.stderr)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    prompts: Deque[Union[str, Dict[str, Any]]] = field(init=False)
    events: Deque[Dict[str, Any]] = field(init=False)
    requests_total: int = 0
    chat_completions_intercepted: int = 0
    comparisons_run: int = 0
    total_wasted_prefill_tokens: int = 0
    total_wasted_ttft_ms: float = 0.0
    shared_prefix_ratio_sum: float = 0.0
    culprit_counts: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.prompts = collections.deque(maxlen=max(2, self.ring_size))
        self.events = collections.deque(maxlen=max(2, self.ring_size))

    def record_request(self) -> None:
        with self._lock:
            self.requests_total += 1

    def inspect_chat_completion(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Compare a chat completion payload against the previous prompt and update stats."""
        with self._lock:
            self.chat_completions_intercepted += 1
            prev = self.prompts[-1] if self.prompts else None
            self.prompts.append(payload)

            if prev is None:
                return None

            report = analyze_prompts(
                [prev, payload],
                model_params_b=self.model_params_b,
                prefill_tok_per_sec=self.prefill_tok_per_sec,
            )
            self.comparisons_run += 1
            self.total_wasted_prefill_tokens += report.wasted_prefill_tokens
            self.total_wasted_ttft_ms += report.estimated_wasted_ttft_ms
            self.shared_prefix_ratio_sum += report.shared_prefix_ratio
            self.culprit_counts[report.culprit_category] = (
                self.culprit_counts.get(report.culprit_category, 0) + 1
            )

            event: Dict[str, Any] = {
                "timestamp": round(time.time(), 3),
                "shared_prefix_ratio": round(report.shared_prefix_ratio, 4),
                "divergence_byte_offset": report.divergence_byte_offset,
                "divergence_token_offset": report.divergence_token_offset,
                "culprit_category": report.culprit_category,
                "wasted_prefill_tokens": report.wasted_prefill_tokens,
                "estimated_wasted_ttft_ms": round(report.estimated_wasted_ttft_ms, 2),
                "fix_suggestion": report.fix_suggestion,
            }
            self.events.append(event)

            if self.log_stream is not None:
                self.log_stream.write(
                    f"[kvscope-proxy] culprit={report.culprit_category} "
                    f"shared={report.shared_prefix_ratio * 100:.1f}% "
                    f"div_byte={report.divergence_byte_offset} "
                    f"div_tok={report.divergence_token_offset} "
                    f"wasted_tok={report.wasted_prefill_tokens} "
                    f"wasted_ttft={report.estimated_wasted_ttft_ms:.1f}ms\n"
                )
                self.log_stream.flush()
            return event

    def snapshot_stats(self) -> Dict[str, Any]:
        with self._lock:
            avg_shared = (
                self.shared_prefix_ratio_sum / self.comparisons_run
                if self.comparisons_run > 0
                else None
            )
            return {
                "upstream": self.upstream_url,
                "ring_size": self.ring_size,
                "buffered_prompts": len(self.prompts),
                "requests_total": self.requests_total,
                "chat_completions_intercepted": self.chat_completions_intercepted,
                "comparisons_run": self.comparisons_run,
                "avg_shared_prefix_ratio": (
                    round(avg_shared, 4) if avg_shared is not None else None
                ),
                "total_wasted_prefill_tokens": self.total_wasted_prefill_tokens,
                "total_wasted_ttft_ms": round(self.total_wasted_ttft_ms, 2),
                "culprit_counts": dict(self.culprit_counts),
                "recent_events": list(self.events),
            }


def parse_listen_address(listen: str) -> Tuple[str, int]:
    """Parse 'host:port' (or ':port') into (host, port)."""
    raw = listen.strip()
    if ":" not in raw:
        raise ValueError(f"Invalid --listen address {listen!r}: expected host:port")
    host, port_str = raw.rsplit(":", 1)
    host = host or "127.0.0.1"
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port in --listen {listen!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"Port out of range in --listen {listen!r}")
    return host, port


class KVProxyServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared ProxyState and parsed upstream target."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        upstream_url: str,
        ring_size: int = 64,
        timeout: float = 30.0,
        model_params_b: float = 70.0,
        prefill_tok_per_sec: float = 4000.0,
        log_stream: Optional[TextIO] = sys.stderr,
    ) -> None:
        validated = validate_http_url(upstream_url).rstrip("/")
        self.upstream_parsed = urllib.parse.urlparse(validated)
        self.upstream_timeout = timeout
        self.proxy_state = ProxyState(
            upstream_url=validated,
            ring_size=ring_size,
            model_params_b=model_params_b,
            prefill_tok_per_sec=prefill_tok_per_sec,
            log_stream=log_stream,
        )
        super().__init__(server_address, _KVProxyHandler)


class _KVProxyHandler(http.server.BaseHTTPRequestHandler):
    server: KVProxyServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress default noisy BaseHTTPRequestHandler stderr logging.
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method: str) -> None:
        parsed_req = urllib.parse.urlparse(self.path)
        if method == "GET" and parsed_req.path == "/kvscope/stats":
            self._send_json(200, self.server.proxy_state.snapshot_stats())
            return

        self.server.proxy_state.record_request()

        content_len = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(content_len) if content_len > 0 else b""

        if method == "POST" and parsed_req.path.rstrip("/") == "/v1/chat/completions" and body:
            try:
                parsed_body = json.loads(body.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                parsed_body = None
            if isinstance(parsed_body, dict):
                self.server.proxy_state.inspect_chat_completion(parsed_body)

        upstream = self.server.upstream_parsed
        target_path = upstream.path.rstrip("/") + self.path
        if not target_path.startswith("/"):
            target_path = "/" + target_path

        fwd_headers = {
            k: v
            for k, v in self.headers.items()
            if k.lower() not in _HOP_BY_HOP_HEADERS
        }
        fwd_headers["Host"] = upstream.netloc
        if body:
            fwd_headers["Content-Length"] = str(len(body))

        conn_cls = (
            http.client.HTTPSConnection
            if upstream.scheme.lower() == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(
            upstream.hostname or "127.0.0.1",
            upstream.port or (443 if upstream.scheme.lower() == "https" else 80),
            timeout=self.server.upstream_timeout,
        )
        try:
            conn.request(method, target_path, body=body if body else None, headers=fwd_headers)
            resp = conn.getresponse()
            resp_body = resp.read()
            self.send_response(resp.status, resp.reason)
            for hdr_k, hdr_v in resp.getheaders():
                if hdr_k.lower() in _HOP_BY_HOP_HEADERS:
                    continue
                self.send_header(hdr_k, hdr_v)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            if method != "HEAD" and resp_body:
                self.wfile.write(resp_body)
        except OSError as exc:
            self._send_json(502, {"error": f"Upstream error: {exc}"})
        finally:
            conn.close()

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def do_PUT(self) -> None:
        self._forward("PUT")

    def do_DELETE(self) -> None:
        self._forward("DELETE")

    def do_HEAD(self) -> None:
        self._forward("HEAD")

    def do_OPTIONS(self) -> None:
        self._forward("OPTIONS")


def create_proxy_server(
    listen: str = "127.0.0.1:8001",
    upstream: str = "http://127.0.0.1:8000",
    ring_size: int = 64,
    timeout: float = 30.0,
    model_params_b: float = 70.0,
    prefill_tok_per_sec: float = 4000.0,
    log_stream: Optional[TextIO] = sys.stderr,
) -> KVProxyServer:
    """Create a configured KVProxyServer ready to serve_forever()."""
    host, port = parse_listen_address(listen)
    return KVProxyServer(
        (host, port),
        upstream_url=upstream,
        ring_size=ring_size,
        timeout=timeout,
        model_params_b=model_params_b,
        prefill_tok_per_sec=prefill_tok_per_sec,
        log_stream=log_stream,
    )
