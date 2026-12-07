"""Command-line interface for kvscope."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from kvscope import __version__
from kvscope.mcp_server import run_mcp_server
from kvscope.prefix_xray import analyze_prompts, format_xray_report
from kvscope.proxy import create_proxy_server
from kvscope.scraper import DemoWorkloadGenerator, KVMetricsSnapshot, MetricsScraper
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

    report = analyze_prompts(
        prompts,
        model_params_b=args.model_params_b,
        prefill_tok_per_sec=args.prefill_tps,
    )

    if args.json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_xray_report(report, color=not args.no_color))
    return 0


def _run_monitor_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kvscope",
        description=(
            "nvtop for the KV cache of vLLM, SGLang & paged-infer: per-replica KV "
            "usage, preemptions, KV offload tiers, PD transfer, and silent "
            "prefix-cache misses."
        ),
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="vLLM / SGLang / paged-infer base URL or /metrics endpoint.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic bursty-workload replay with zero GPU required.",
    )
    parser.add_argument(
        "--engine",
        choices=["vllm", "sglang", "paged-infer"],
        default="vllm",
        help="Simulated engine profile in --demo mode (default: vllm).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Refresh interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Render a single snapshot and exit.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Number of frames to render before exiting (0 = infinite unless --once).",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON snapshot(s).")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    max_steps = 1 if args.once else (args.steps if args.steps > 0 else None)
    history: List[KVMetricsSnapshot] = []
    gen = DemoWorkloadGenerator(engine=args.engine) if args.demo else None
    scraper: Optional[MetricsScraper] = None
    if gen is None:
        try:
            scraper = MetricsScraper(args.url)
        except ValueError as exc:
            print(f"kvscope: error: {exc}", file=sys.stderr)
            return 2
    target = f"demo ({args.engine})" if args.demo else args.url
    culprits = DemoWorkloadGenerator.DEMO_CULPRITS if args.demo else None

    step = 0
    try:
        while max_steps is None or step < max_steps:
            if gen is not None:
                # In --once mode, advance to the preemption-storm frame for an informative snapshot
                if args.once and step == 0:
                    for _ in range(5):
                        snap = gen.next_snapshot()
                    history = gen.history[:-1]
                else:
                    snap = gen.next_snapshot()
                    history = gen.history[:-1]
            else:
                assert scraper is not None
                try:
                    snap = scraper.scrape()
                except (ConnectionError, ValueError) as exc:
                    print(f"kvscope: error: {exc}", file=sys.stderr)
                    return 1
                history = scraper.history[:-1]

            if args.json:
                sys.stdout.write(json.dumps(snap.to_dict()) + "\n")
                sys.stdout.flush()
            else:
                if not args.once and step > 0 and sys.stdout.isatty():
                    sys.stdout.write("\033[2J\033[H")
                sys.stdout.write(
                    render_dashboard(
                        snap,
                        history=history,
                        target=target,
                        culprits=culprits,
                        color=not args.no_color,
                    )
                )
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
