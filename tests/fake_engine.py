"""A fake vLLM-like server for tests: a hard batch cap and a FIFO queue.

Importable (FakeEngine, start_fake) and runnable as a server command, so autotune tests can
launch it as a real subprocess:  python tests/fake_engine.py --port P --max-num-seqs 4
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeEngine:
    """A vLLM-like server with a hard batch cap: at most `cap` requests decode at once,
    the rest wait in a FIFO queue. KV usage stays low, so the right diagnosis is batch_limit."""

    def __init__(self, cap: int = 4, step_s: float = 0.01, kv_blocks: int = 0, prefill_s_per_token: float = 0.0):
        self.cap = cap
        self.step_s = step_s
        # Optional prefix cache: LRU of 16-word blocks; a missed token costs prefill time.
        self.kv_blocks = kv_blocks
        self.prefill_s = prefill_s_per_token
        self.blocks: OrderedDict = OrderedDict()
        self.hits = 0
        self.queries = 0
        self.sem = threading.Semaphore(cap)
        self.lock = threading.Lock()
        self.running = 0
        self.waiting = 0
        self.reject_ignore_eos = False
        self.flags: dict = {}  # launch flags, served at /kvscope-fake/flags so tests can tell trials apart

    def metrics(self) -> str:
        with self.lock:
            r, w = self.running, self.waiting
        kv = len(self.blocks) / self.kv_blocks if self.kv_blocks else 0.5 * r / self.cap
        return (
            f'vllm:num_requests_running{{engine="0"}} {r}\n'
            f'vllm:num_requests_waiting{{engine="0"}} {w}\n'
            f'vllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
            'vllm:num_preemptions_total{engine="0"} 0\n'
            f'vllm:prefix_cache_queries_total{{engine="0"}} {self.queries if self.kv_blocks else 100}\n'
            f'vllm:prefix_cache_hits_total{{engine="0"}} {self.hits}\n'
        )

    def prefill(self, prompt: str) -> float:
        """Look the prompt up in the prefix cache; return the prefill time of its missed tokens."""
        if not self.kv_blocks:
            return 0.0
        words = prompt.split()
        keys = [hash(tuple(words[: i + 16])) for i in range(0, len(words) - 15, 16)]
        with self.lock:
            hit = 0
            for k in keys:
                if k not in self.blocks:
                    break
                self.blocks.move_to_end(k)
                hit += 1
            for k in keys[hit:]:
                self.blocks[k] = True
                if len(self.blocks) > self.kv_blocks:
                    self.blocks.popitem(last=False)
            self.hits += 16 * hit
            self.queries += len(words)
        return (len(words) - 16 * hit) * self.prefill_s


def start_fake(engine: FakeEngine, port: int = 0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # noqa: D401
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/metrics":
                self._send(200, engine.metrics().encode(), "text/plain")
            elif self.path == "/v1/models":
                self._send(200, json.dumps({"data": [{"id": "fake-model"}]}).encode())
            elif self.path == "/kvscope-fake/flags":
                self._send(200, json.dumps(engine.flags).encode())
            elif self.path == "/version":
                self._send(200, b'{"version": "0.0-fake"}')
            else:
                self._send(404, b"{}")

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if engine.reject_ignore_eos and "ignore_eos" in body:
                self._send(400, b'{"error": "unknown field ignore_eos"}')
                return
            n = int(body["max_tokens"])
            with engine.lock:
                engine.waiting += 1
            engine.sem.acquire()
            with engine.lock:
                engine.waiting -= 1
                engine.running += 1
            try:
                time.sleep(engine.prefill(body["prompt"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for _ in range(n):
                    time.sleep(engine.step_s)
                    self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
                    self.wfile.flush()
                usage = {"choices": [], "usage": {"completion_tokens": n, "prompt_tokens": len(body["prompt"].split())}}
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
            finally:
                with engine.lock:
                    engine.running -= 1
                engine.sem.release()
            self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--step-ms", type=float, default=10.0)
    ap.add_argument("--max-num-batched-tokens", type=int, default=0)  # accepted, logged, unused
    ap.add_argument("--fail-if-seqs-above", type=int, default=0)  # simulate a config that will not start
    args = ap.parse_args()
    if args.fail_if_seqs_above and args.max_num_seqs > args.fail_if_seqs_above:
        raise SystemExit("ValueError: max_num_seqs too large for this fake GPU")
    print(f"fake engine: max_num_seqs={args.max_num_seqs} max_num_batched_tokens=2048", flush=True)
    engine = FakeEngine(cap=args.max_num_seqs, step_s=args.step_ms / 1000)
    engine.flags = {"max_num_seqs": args.max_num_seqs, "max_num_batched_tokens": args.max_num_batched_tokens}
    srv, _url = start_fake(engine, args.port)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
