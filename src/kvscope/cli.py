"""Command-line interface for kvscope."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from kvscope import __version__
from kvscope.live import run_live
from kvscope.mcp_server import run_mcp_server
from kvscope.prefix_xray import ServerTokenizer, analyze_prompts, format_xray_report
from kvscope.proxy import create_proxy_server
from kvscope.scraper import DemoWorkloadGenerator, KVMetricsSnapshot, MetricsScraper, discover_server
from kvscope.tui import render_dashboard


def _run_prefix_xray_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kvscope prefix-xray",
        description="Diagnose exact byte/token offset of silent KV prefix-cache misses.",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="2+ prompt text or OpenAI chat JSON files to compare.",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    parser.add_argument(
        "--model-params-b",
        type=float,
        default=70.0,
        help="Model parameter count in billions for FLOP waste estimate (default: 70).",
    )
    parser.add_argument(
        "--prefill-tps",
        type=float,
        default=4000.0,
        help="Assumed prefill tokens/sec for TTFT waste estimate (default: 4000).",
    )
    parser.add_argument(
        "--url",
        help="vLLM / SGLang server whose /tokenize (and chat template) gives exact token offsets.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
        help="KV block size used to count reusable blocks (vLLM default 16; SGLang radix cache: 1).",
    )
    args = parser.parse_args(argv)

    if len(args.files) < 2:
        print("kvscope prefix-xray: error: provide at least 2 prompt files.", file=sys.stderr)
        return 2

    prompts: List[str] = []
    for raw_path in args.files:
        p = Path(raw_path)
        if not p.exists():
            print(f"kvscope prefix-xray: error: file not found: {raw_path}", file=sys.stderr)
            return 2
        prompts.append(p.read_text(encoding="utf-8", errors="replace"))

    tokenizer = None
    if args.url:
        try:
            tokenizer = ServerTokenizer(args.url)
        except (ConnectionError, ValueError) as exc:
            print(f"kvscope prefix-xray: {exc}", file=sys.stderr)
            return 1
    try:
        report = analyze_prompts(
            prompts,
            model_params_b=args.model_params_b,
            prefill_tok_per_sec=args.prefill_tps,
            tokenizer=tokenizer,
            block_size=max(1, args.block_size),
        )
    except ConnectionError as exc:
        print(f"kvscope prefix-xray: {exc}", file=sys.stderr)
        return 1

    if args.json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_xray_report(report, color=not args.no_color))
    return 0


_MONITOR_EPILOG = """examples:
  kvscope                          find a vLLM / SGLang server on localhost:8000 or :30000
  kvscope http://gpu-box:8000      watch a remote server
  kvscope --demo                   scripted replay, no GPU needed
  kvscope URL --once --json        one machine-readable snapshot

other commands:
  kvscope prefix-xray A B [...]    find what breaks prefix caching between prompts
  kvscope proxy                    run prefix-xray on live /v1/chat/completions traffic
  kvscope mcp                      MCP server for coding agents
"""


def _run_monitor_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kvscope",
        description="nvtop for the KV cache of vLLM and SGLang servers.",
        epilog=_MONITOR_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("target", nargs="?", help="Server base URL or /metrics URL (default: auto-detect).")
    parser.add_argument("--url", help=argparse.SUPPRESS)  # kept for 0.2 compatibility
    parser.add_argument("--demo", action="store_true", help="Scripted replay of a real-looking workload, no GPU.")
    parser.add_argument(
        "--engine",
        choices=["vllm", "sglang"],
        default="vllm",
        help="Engine to imitate in --demo (default: vllm).",
    )
    parser.add_argument("-n", "--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1).")
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit.")
    parser.add_argument("--steps", type=int, default=0, help="Print N snapshots and exit (non-interactive).")
    parser.add_argument("--json", action="store_true", help="Print JSON lines instead of the dashboard.")
    parser.add_argument("--no-color", action="store_true", help="Disable colors (also honours NO_COLOR).")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    color = not args.no_color and "NO_COLOR" not in os.environ
    url = args.target or args.url
    if args.demo:
        gen = DemoWorkloadGenerator(engine=args.engine)
        target = "demo"
        if args.once:  # show the most eventful moment
            for _ in range(6):
                gen.next_snapshot()

        def sample() -> KVMetricsSnapshot:
            return gen.next_snapshot()

        def history() -> List[KVMetricsSnapshot]:
            return gen.history[:-1]

        def reset() -> None:
            del gen.history[:-1]

    else:
        if url is None:
            url = discover_server()
            if url is None:
                print(
                    "kvscope: no vLLM or SGLang server found on localhost:8000 or localhost:30000.\n"
                    "  Point it at one:  kvscope http://<host>:<port>\n"
                    "  Or look around:   kvscope --demo",
                    file=sys.stderr,
                )
                return 1
        try:
            scraper = MetricsScraper(url)
        except ValueError as exc:
            print(f"kvscope: error: {exc}", file=sys.stderr)
            return 2
        target = url

        def sample() -> KVMetricsSnapshot:
            snap = scraper.scrape()
            if snap.engine == "unknown":
                scraper.history.pop()
                raise ConnectionError(
                    f"{scraper.url} answered, but with no vLLM, SGLang or paged-infer metrics. Is this the right port?"
                )
            return snap

        def history() -> List[KVMetricsSnapshot]:
            return scraper.history[:-1]

        def reset() -> None:
            del scraper.history[:-1]

    interactive = sys.stdout.isatty() and not (args.once or args.json or args.steps)
    if interactive:
        state: dict = {"snap": None, "error": None}

        def tick() -> None:
            try:
                state["snap"], state["error"] = sample(), None
            except ConnectionError as exc:
                state["error"] = f"{exc}  (retrying)"

        def render(width: int, footer: str) -> str:
            if state["snap"] is None:
                return f"kvscope · {target}\n\n{state['error'] or 'connecting…'}\n\n{footer}\n"
            return render_dashboard(
                state["snap"],
                history(),
                target=target,
                color=color,
                width=width,
                footer=footer,
                banner=state["error"],
            )

        return run_live(tick, render, reset, max(0.2, args.interval))

    max_steps = 1 if args.once else (args.steps if args.steps > 0 else None)
    width = shutil.get_terminal_size((100, 40)).columns
    step = 0
    try:
        while max_steps is None or step < max_steps:
            try:
                snap = sample()
            except ConnectionError as exc:
                print(f"kvscope: {exc}", file=sys.stderr)
                return 1
            if args.json:
                sys.stdout.write(json.dumps(snap.to_dict()) + "\n")
            else:
                if step:
                    sys.stdout.write("\n")
                sys.stdout.write(render_dashboard(snap, history(), target=target, color=color, width=width))
            sys.stdout.flush()
            step += 1
            if max_steps is None or step < max_steps:
                time.sleep(max(0.05, args.interval))
    except KeyboardInterrupt:
        return 0
    return 0


def _run_proxy_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kvscope proxy",
        description=(
            "Zero-dependency HTTP reverse proxy ('Wireshark for KV Prefix Cache') "
            "that intercepts /v1/chat/completions, detects prefix divergence via "
            "prefix-xray, and serves live JSON stats at GET /kvscope/stats."
        ),
    )
    parser.add_argument(
        "--listen",
        default="127.0.0.1:8001",
        help="Listen address in host:port format (default: 127.0.0.1:8001).",
    )
    parser.add_argument(
        "--upstream",
        default="http://127.0.0.1:8000",
        help="Upstream LLM server URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--ring-size",
        type=int,
        default=64,
        help="Number of recent prompts/events kept in ring buffer (default: 64).",
    )
    parser.add_argument(
        "--model-params-b",
        type=float,
        default=70.0,
        help="Model parameter count in billions for FLOP waste estimate (default: 70).",
    )
    parser.add_argument(
        "--prefill-tps",
        type=float,
        default=4000.0,
        help="Assumed prefill tokens/sec for TTFT waste estimate (default: 4000).",
    )
    args = parser.parse_args(argv)

    try:
        server = create_proxy_server(
            listen=args.listen,
            upstream=args.upstream,
            ring_size=args.ring_size,
            model_params_b=args.model_params_b,
            prefill_tok_per_sec=args.prefill_tps,
        )
    except ValueError as exc:
        print(f"kvscope proxy: error: {exc}", file=sys.stderr)
        return 2

    host, port = server.server_address[:2]
    print(
        f"kvscope proxy listening on http://{host}:{port} -> {server.proxy_state.upstream_url} "
        f"(stats: http://{host}:{port}/kvscope/stats)",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list:
        if args_list[0] == "prefix-xray":
            return _run_prefix_xray_cmd(args_list[1:])
        if args_list[0] == "proxy":
            return _run_proxy_cmd(args_list[1:])
        if args_list[0] == "mcp":
            return run_mcp_server()
    return _run_monitor_cmd(args_list)


if __name__ == "__main__":
    sys.exit(main())
