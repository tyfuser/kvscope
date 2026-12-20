"""Command-line interface for kvscope."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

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


_MONITOR_EPILOG = """start here (no GPU needed):
  kvscope twin predict --demo --input-len 1024 --output-len 256   capacity, what limits it, what next
  kvscope twin report --demo --input-len 1024 --output-len 256 --out r.html   the same as one page

the core: calibrate once, predict any what-if in seconds, check it on your own runs
  kvscope twin calibrate URL       measure an idle server (~2 min) -> cal.json
  kvscope twin predict cal.json    max req/s under your SLOs, its limit, configs compared
  kvscope twin report cal.json     one HTML page: capacity, what each knob is worth, best config
  kvscope twin check cal.json bench-*.json   score the twin on `vllm bench serve` runs you have
  kvscope tune [URL]               measure the max load under SLOs on the server itself, and why

more tools
  kvscope headroom [URL]           how much more of today's traffic a running server takes
  kvscope exporter URL --twin CAL  live page and Prometheus /metrics with headroom
  kvscope autotune -- <serve cmd>  search a few flags for the most goodput (slow: 15-45 min)
  kvscope ab --a CMD --b CMD       is server B better than A beyond run-to-run noise
  kvscope tune URL --baseline OLD  CI gate: exit 3 if capacity fell (also `kvscope compare OLD NEW`)
  kvscope profile URL --trace-dir  where a decode step's time goes (torch profiler)
  kvscope prefix-xray A B [...]    what breaks prefix caching between prompts
  kvscope validate                 pre-register predictions for your server, then score them
  kvscope [URL]                    live KV-cache dashboard (this command; --demo to try it)

experimental (unvalidated or failed their own test; need --experimental)
  kvscope twin advise, twin link, twin --gpu / --tp / --trace, headroom --online, agent, proxy, mcp

watch a server (this command):
  kvscope                          find a vLLM / SGLang server on localhost:8000 or :30000
  kvscope http://gpu-box:8000      watch a remote server
  kvscope URL --once --json        one machine-readable snapshot
"""


def _run_monitor_cmd(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="kvscope",
        description=(
            "Capacity of vLLM and SGLang servers: how much load one sustains under your latency SLOs, "
            "what limits it and what would raise it. With no command, a live KV-cache dashboard."
        ),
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


_TUNE_EPILOG = """examples:
  kvscope tune                               auto-detect the server, chat-like defaults
  kvscope tune URL --slo-ttft 1 --slo-tpot 0.05
  kvscope tune URL --input-len 2000 --output-len 300 --dist lognormal
  kvscope tune URL --dataset sharegpt.jsonl --out result.json
  kvscope tune URL --rates 2,4,6,8           skip the probe, sweep these req/s

It sends real load: run it against a server you own, not a shared one.
Methodology: https://github.com/tyfuser/kvscope/blob/main/docs/tune-methodology.md
"""


def _run_tune_cmd(argv: Sequence[str]) -> int:
    from kvscope.tune import TuneConfig, Workload, default_client_procs, format_report, run_tune

    parser = argparse.ArgumentParser(
        prog="kvscope tune",
        description=(
            "Load-test a vLLM / SGLang server: find the highest request rate that still meets your "
            "latency SLOs, and the bottleneck (KV memory, batch cap, prefill or decode compute) behind it."
        ),
        epilog=_TUNE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    parser.add_argument("--model", help="Model name (default: first from /v1/models).")
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    parser.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    parser.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
    parser.add_argument("--input-len", type=int, default=512, help="Mean prompt length in tokens (default: 512).")
    parser.add_argument("--output-len", type=int, default=128, help="Mean output length in tokens (default: 128).")
    parser.add_argument("--dist", choices=["fixed", "lognormal"], default="fixed", help="Length distribution.")
    parser.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="CV of inter-arrival times: 1 is Poisson (default); production traffic is often 2-4.",
    )
    _prefix_args(parser)
    parser.add_argument("--dataset", help="JSONL prompts ({prompt, max_tokens} or ShareGPT conversations).")
    parser.add_argument(
        "--trace",
        help="Replay a request trace (Mooncake JSONL with prefix hashes, BurstGPT CSV, or time/input_len/"
        "output_len): its lengths and burst pattern, scaled to each tested rate.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Fixed measured seconds per rate. Default: adaptive, each rate runs until its result is clear.",
    )
    parser.add_argument("--max-duration", type=float, default=90.0, help="Adaptive: longest window per rate (90).")
    parser.add_argument(
        "--confirm-requests",
        type=int,
        default=150,
        help="Adaptive: confirm the answer with windows of at least N arrivals (150; 0 = off).",
    )
    parser.add_argument("--warmup", type=float, default=5.0, help="Minimum unmeasured seconds per rate (5).")
    parser.add_argument(
        "--client-procs",
        type=int,
        help="Processes sending requests (default: half the CPUs, at most 8). One Python process "
        "parses only a few tens of thousands of streamed tokens per second.",
    )
    parser.add_argument("--max-concurrency", type=int, default=256, help="Probe ceiling (default: 256).")
    parser.add_argument("--rates", help="Comma-separated req/s to sweep; skips the capacity probe.")
    parser.add_argument("--quick", action="store_true", help="Shorter windows (at most 30s per rate): a rough answer.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--out", help="Also write the full JSON report here.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of the report.")
    parser.add_argument("--no-color", action="store_true", help="Disable colors (also honours NO_COLOR).")
    parser.add_argument(
        "--baseline", help="An earlier `--out` report: exit 3 if capacity fell more than --tolerance (for CI)."
    )
    parser.add_argument(
        "--gpu-power",
        nargs="?",
        const="",
        help="Sample GPU power with nvidia-smi (on the GPU host) for tokens per joule; optional GPU ids, e.g. 0,1.",
    )
    parser.add_argument("--tolerance", type=float, default=0.10, help="Allowed capacity drop vs --baseline (0.10).")
    args = parser.parse_args(argv)
    baseline = None
    if args.baseline:
        from kvscope.compare import load

        try:
            baseline = load(args.baseline)
        except (OSError, ValueError) as exc:
            print(f"kvscope tune: --baseline: {exc}", file=sys.stderr)
            return 2

    url = args.target or discover_server()
    if url is None:
        print("kvscope tune: no vLLM or SGLang server found on localhost:8000 or :30000.", file=sys.stderr)
        return 1
    try:
        rates = [float(x) for x in args.rates.split(",") if x.strip()] if args.rates else None
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            args.dataset,
            args.seed,
            args.burstiness,
            args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
    except (ValueError, OSError) as exc:
        print(f"kvscope tune: error: {exc}", file=sys.stderr)
        return 2
    cfg = TuneConfig(
        slo_ttft=args.slo_ttft,
        slo_tpot=args.slo_tpot,
        attainment_target=args.attain,
        duration=args.duration or 30.0,
        adaptive=args.duration is None,
        max_duration=30.0 if args.quick else args.max_duration,
        min_duration=5.0 if args.quick else 10.0,
        confirm_requests=args.confirm_requests,
        warmup=2.0 if args.quick else args.warmup,
        max_concurrency=max(1, args.max_concurrency),
        seed=args.seed,
        client_procs=args.client_procs or default_client_procs(),
        power_gpus=None if args.gpu_power is None else [int(x) for x in args.gpu_power.split(",") if x.strip()],
    )

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    try:
        report = run_tune(url, workload, cfg, model=args.model, rates=rates, progress=progress)
    except ConnectionError as exc:
        print(f"kvscope tune: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("kvscope tune: interrupted", file=sys.stderr)
        return 130
    data = report.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if args.json:
        sys.stdout.write(json.dumps(data, indent=2) + "\n")
    else:
        color = not args.no_color and "NO_COLOR" not in os.environ and sys.stdout.isatty()
        sys.stdout.write("\n" + format_report(report, color=color))
    if baseline is not None:
        from kvscope.compare import compare, exit_code, format_comparison

        c = compare(baseline, data, args.tolerance)
        (sys.stderr if args.json else sys.stdout).write("\n" + format_comparison(c))
        return exit_code(c)
    return 0


def _run_compare_cmd(argv: Sequence[str]) -> int:
    from kvscope.compare import compare, exit_code, format_comparison, load

    parser = argparse.ArgumentParser(
        prog="kvscope compare",
        description="Compare two `kvscope tune --out` reports. Exit 3 if max sustainable rate fell more "
        "than --tolerance, 2 if they tested different workloads or SLOs, else 0.",
    )
    parser.add_argument("before", help="Earlier report (JSON from `kvscope tune --out`).")
    parser.add_argument("after", help="Later report.")
    parser.add_argument("--tolerance", type=float, default=0.10, help="Allowed capacity drop (default 0.10).")
    args = parser.parse_args(argv)
    try:
        c = compare(load(args.before), load(args.after), args.tolerance)
    except (OSError, ValueError) as exc:
        print(f"kvscope compare: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(format_comparison(c))
    return exit_code(c)


_AUTOTUNE_EPILOG = """examples:
  kvscope autotune -- vllm serve Qwen/Qwen2.5-7B-Instruct
  kvscope autotune --slo-ttft 1 --slo-tpot 0.05 -- python -m sglang.launch_server --model-path M
  kvscope autotune --dataset prompts.jsonl --out tuned.json -- vllm serve M --tensor-parallel-size 2

Everything after "--" is your normal serve command. autotune starts it, measures it with
`kvscope tune`, changes the one flag behind the bottleneck, restarts, and keeps the change only
if the max sustainable rate improves. It prints the best command at the end. It needs the
port to itself and the GPUs your command uses; run it where you would run the server.
"""


def _run_autotune_cmd(argv: Sequence[str]) -> int:
    from kvscope.autotune import TwinGuide, autotune, format_command, format_result, prepare_command
    from kvscope.tune import TuneConfig, Workload, default_client_procs

    argv = list(argv)
    if "--" in argv:
        split = argv.index("--")
        opts, server_cmd = argv[:split], argv[split + 1 :]
    else:
        opts, server_cmd = argv, []
    parser = argparse.ArgumentParser(
        prog="kvscope autotune",
        usage="kvscope autotune [options] -- <your vllm / sglang serve command>",
        description="Find the vLLM / SGLang flags that maximise goodput under your latency SLOs.",
        epilog=_AUTOTUNE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--engine", choices=["vllm", "sglang"], help="Override engine detection.")
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    parser.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    parser.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
    parser.add_argument("--input-len", type=int, default=512, help="Mean prompt length in tokens (default: 512).")
    parser.add_argument("--output-len", type=int, default=128, help="Mean output length in tokens (default: 128).")
    parser.add_argument("--dist", choices=["fixed", "lognormal"], default="fixed", help="Length distribution.")
    parser.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="CV of inter-arrival times: 1 is Poisson (default); production traffic is often 2-4.",
    )
    _prefix_args(parser)
    parser.add_argument("--dataset", help="JSONL prompts ({prompt, max_tokens} or ShareGPT conversations).")
    parser.add_argument(
        "--trace",
        help="Replay a request trace (Mooncake JSONL with prefix hashes, BurstGPT CSV, or time/input_len/"
        "output_len): its lengths and burst pattern, scaled to each tested rate.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        help="Fixed measured seconds per rate. Default: adaptive, each rate runs until its result is clear.",
    )
    parser.add_argument("--max-duration", type=float, default=90.0, help="Adaptive: longest window per rate (90).")
    parser.add_argument("--warmup", type=float, default=3.0, help="Minimum unmeasured seconds per rate (3).")
    parser.add_argument(
        "--client-procs",
        type=int,
        help="Processes sending requests (default: half the CPUs, at most 8). One Python process "
        "parses only a few tens of thousands of streamed tokens per second.",
    )
    parser.add_argument("--max-trials", type=int, default=6, help="Server launches, baseline included (6).")
    parser.add_argument("--min-gain", type=float, default=0.03, help="Keep a change only above this gain (0.03).")
    parser.add_argument("--allow-fp8-kv", action="store_true", help="Allow an fp8 KV cache (slightly lossy).")
    parser.add_argument(
        "--twin",
        nargs="*",
        metavar="CAL",
        help="vLLM: predict each change with the twin first and skip the ones it predicts no gain for. "
        "Give calibration files of this server, or none to calibrate your command's server (~2 min).",
    )
    parser.add_argument("--ready-timeout", type=float, default=900.0, help="Seconds to wait for startup (900).")
    parser.add_argument("--log-dir", default="kvscope-autotune", help="Server logs per trial (./kvscope-autotune).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--out", help="Write the full JSON result (every trial's tune report) here.")
    parser.add_argument("--dry-run", action="store_true", help="Print the baseline command and exit.")
    parser.add_argument("--no-color", action="store_true", help="Disable colors (also honours NO_COLOR).")
    args = parser.parse_args(opts)
    if not server_cmd:
        parser.error('give your serve command after "--", e.g. kvscope autotune -- vllm serve MODEL')

    from kvscope.autotune import detect_engine

    engine = args.engine or detect_engine(server_cmd)
    if engine is None:
        print("kvscope autotune: cannot tell if this is vLLM or SGLang; pass --engine.", file=sys.stderr)
        return 2
    if args.dry_run:
        cmd, port = prepare_command(server_cmd, engine)
        print(f"engine: {engine}\nport:   {port}\nbase:   {format_command(cmd)}")
        return 0
    try:
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            args.dataset,
            args.seed,
            args.burstiness,
            args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
    except (ValueError, OSError) as exc:
        print(f"kvscope autotune: error: {exc}", file=sys.stderr)
        return 2
    cfg = TuneConfig(
        slo_ttft=args.slo_ttft,
        slo_tpot=args.slo_tpot,
        attainment_target=args.attain,
        duration=args.duration or 15.0,
        adaptive=args.duration is None,
        max_duration=args.max_duration,
        warmup=args.warmup,
        seed=args.seed,
        client_procs=args.client_procs or default_client_procs(),
    )

    def progress(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    twin = None
    if args.twin is not None:
        from kvscope.twin import Calibration

        if engine != "vllm":
            print("kvscope autotune: --twin models vLLM only.", file=sys.stderr)
            return 2
        try:
            cals = [Calibration.load(f) for f in args.twin]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"kvscope autotune: error: --twin: {exc}", file=sys.stderr)
            return 2
        twin = TwinGuide(workload, cfg, cals)

    try:
        result = autotune(
            server_cmd,
            workload,
            cfg,
            engine=engine,
            max_trials=max(1, args.max_trials),
            min_gain=args.min_gain,
            allow_lossy=args.allow_fp8_kv,
            log_dir=Path(args.log_dir),
            ready_timeout=args.ready_timeout,
            progress=progress,
            twin=twin,
        )
    except KeyboardInterrupt:
        print("kvscope autotune: interrupted (server stopped)", file=sys.stderr)
        return 130
    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    color = not args.no_color and "NO_COLOR" not in os.environ and sys.stdout.isatty()
    sys.stdout.write("\n" + format_result(result, cfg, color=color))
    return 0 if result.best is not None else 1


_TWIN_EPILOG = """\
examples:
  kvscope twin calibrate http://localhost:8000 --out cal.json      # 4-8 minutes, any load-free server
  kvscope twin predict cal.json --input-len 2000 --output-len 300 --slo-ttft 1 --slo-tpot 0.05
  kvscope twin predict cal.json --max-num-seqs 64,128,256          # what-if: compare configs
  kvscope twin predict cal1.json cal2.json cal3.json ...           # report the spread over calibrations
  kvscope twin report --demo --input-len 1024 --output-len 256      # try it without a GPU
  kvscope twin predict cal.json --trace mooncake.jsonl             # replay a recorded trace
  kvscope twin check cal.json bench-*.json --slo-ttft 1            # vs your vllm bench serve runs

Experimental. The twin calibrates a running server through its API and /metrics, then
simulates continuous batching to predict SLO capacity for workloads and configs you have
not run. Pre-registered on A800 / vLLM 0.32: Llama-3-8B 4.2% mean error, TP=2
4.6%, shared-prefix workloads 10.6% (43.8% without prefix modelling); earlier rounds 6.9-10.0%
on four models, and 10.0% vs Vidur's 13.0%. Carrying a calibration to another TP size is less
accurate (13-16%); to another GPU it is not validated yet. Every round, failures included, is in docs/validation.
Confirm a chosen config with `kvscope tune`.
"""


_VALIDATION_HELP = (
    "Scored checks of the twin on this server, from `kvscope validate score`: its intervals, and with "
    "5+ points a correction for its bias here. Default: the built-in checks (Qwen2.5 and Llama-3, A800 and RTX 5090)."
)


def _trust(path: Optional[str]):
    """(points, correction factor, description) for intervals around predictions."""
    from kvscope.validation import BUILTIN, correction, load

    if not path:
        return (
            BUILTIN,
            1.0,
            (f"{len(BUILTIN)} pre-registered checks on A800 and RTX 5090 (Qwen2.5 and Llama-3, vLLM 0.32)"),
        )
    pts = load(path)
    return pts, correction(pts), f"{len(pts)} checks on this server ({path})"


_DEMO_HELP = "Use calibrations bundled with kvscope (Qwen2.5-7B, one A800) instead of your own: no GPU needed."


def _demo_calibrations() -> List[str]:
    from importlib.resources import files

    return [str(files("kvscope") / "data" / f"demo-a800-qwen2.5-7b-{k}.json") for k in (1, 2, 3)]


def _run_twin_cmd(argv: Sequence[str]) -> int:
    from kvscope.tune import Workload
    from kvscope.twin import (
        Calibration,
        EngineSpec,
        ServerBusy,
        TwinModel,
        calibrate,
        cpu_regime_warning,
        predict_capacities,
    )

    parser = argparse.ArgumentParser(
        prog="kvscope twin",
        description="Digital twin of a vLLM server (experimental): calibrate once, predict SLO capacity offline.",
        epilog=_TWIN_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="Measure a running, otherwise idle server (4-8 minutes).")
    c.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    c.add_argument("--model", help="Model name (default: first from /v1/models).")
    c.add_argument("--out", help="Where to write the calibration (default: twin-<model>.json).")
    c.add_argument("--max-prompt", type=int, default=16384, help="Longest prompt to measure (default: 16384).")
    c.add_argument("--force", action="store_true", help="Calibrate even if other requests are running.")
    pr = sub.add_parser("predict", help="Predict the highest request rate that meets the SLOs.")
    pr.add_argument("calibration", nargs="*", help="Calibration file(s); several give a range.")
    pr.add_argument("--demo", action="store_true", help=_DEMO_HELP)
    pr.add_argument("--input-len", type=int, default=512, help="Mean prompt length in tokens (default: 512).")
    pr.add_argument("--output-len", type=int, default=128, help="Mean output length in tokens (default: 128).")
    pr.add_argument("--dist", choices=["fixed", "lognormal"], default="fixed", help="Length distribution.")
    pr.add_argument(
        "--burstiness", type=float, default=1.0, help="CV of inter-arrival times (1 = Poisson, the default)."
    )
    _prefix_args(pr)
    pr.add_argument(
        "--trace",
        help="Replay a request trace (Mooncake JSONL, BurstGPT CSV): its bursts and lengths, at each rate tried.",
    )
    pr.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    pr.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    pr.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
    pr.add_argument(
        "--max-num-seqs",
        default="0",
        help="Batch cap(s), comma-separated (default: the calibrated server's, found by calibration; else 1024).",
    )
    pr.add_argument(
        "--max-num-batched-tokens",
        default="0",
        help="Token budget(s) per step, comma-separated (default: the calibrated server's; else 8192).",
    )
    pr.add_argument("--kv-tokens", type=int, help="KV cache size in tokens (default: the calibrated server's).")
    pr.add_argument("--json", action="store_true", help="Print JSON.")
    pr.add_argument("--validation", help=_VALIDATION_HELP)
    rp = sub.add_parser(
        "report",
        help="One HTML page: capacity and its limit, what each knob is worth, the best config, bursty traffic.",
    )
    rp.add_argument("calibration", nargs="*", help="Calibration file(s) of one server.")
    rp.add_argument("--demo", action="store_true", help=_DEMO_HELP)
    pl = sub.add_parser("plan", help="How many replicas a peak rate needs, and what a million tokens costs.")
    pl.add_argument("calibration", nargs="*", help="Calibration file(s) of one server.")
    pl.add_argument("--demo", action="store_true", help=_DEMO_HELP)
    pl.add_argument("--peak-rate", type=float, required=True, help="Peak request rate to serve, req/s.")
    pl.add_argument("--gpus-per-replica", type=int, default=1, help="GPUs one server uses (default: 1).")
    pl.add_argument("--gpu-hour-cost", type=float, default=0.0, help="Price of one GPU-hour, for the cost line.")
    pl.add_argument("--headroom", type=float, default=0.1, help="Spare capacity to keep (default: 0.1 = 10%%).")
    ad = sub.add_parser(
        "advise",
        help="Which optimisation buys the most capacity for this workload: fp8 weights, fp8 KV, another GPU.",
    )
    ad.add_argument("calibration", nargs="*", help="Calibration file(s) of one server.")
    ad.add_argument("--demo", action="store_true", help=_DEMO_HELP)
    ad.add_argument("--gpus", default="H100,H200,H20,L40S", help="GPUs to compare (default: H100,H200,H20,L40S).")
    for q in (pr, rp, pl, ad):
        q.add_argument("--as-model", metavar="CONFIG", help=_TRANSFER_HELP)
        q.add_argument("--from-config", metavar="CONFIG", help="config.json of the calibrated model.")
        q.add_argument("--gpu", help="Carry the calibration over to this GPU (A100, H100, H200, H20, L40S, ...).")
        q.add_argument("--from-gpu", default="A800", help="The GPU the calibration was made on (default: A800).")
        q.add_argument("--tp", type=int, default=0, help="Predict this tensor-parallel size (needs --from-config).")
        q.add_argument("--from-tp", type=int, default=1, help="Tensor-parallel size of the calibrated server (1).")
        q.add_argument("--link", metavar="FILE", help="TP link constants from `kvscope twin link` (JSON).")
    for q in (rp, pl, ad):
        q.add_argument("--input-len", type=int, default=512, help="Mean prompt length in tokens (default: 512).")
        q.add_argument("--output-len", type=int, default=128, help="Mean output length in tokens (default: 128).")
        q.add_argument("--dist", choices=["fixed", "lognormal"], default="fixed", help="Length distribution.")
        q.add_argument("--burstiness", type=float, default=1.0, help="CV of inter-arrival times (1 = Poisson).")
        _prefix_args(q)
        q.add_argument(
            "--trace",
            help="Replay a request trace (Mooncake JSONL, BurstGPT CSV): its bursts and lengths, at each rate tried.",
        )
        q.add_argument("--validation", help=_VALIDATION_HELP)
        q.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
        q.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
        q.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
        q.add_argument(
            "--max-num-seqs",
            type=int,
            default=0,
            help="The server's batch cap (default: the calibrated server's, found by calibration; else 1024).",
        )
        q.add_argument(
            "--max-num-batched-tokens",
            type=int,
            default=0,
            help="Its token budget (default: the calibrated server's; else 8192).",
        )
        q.add_argument("--kv-tokens", type=int, help="KV cache size in tokens (default: the calibrated server's).")
        q.add_argument("--json", action="store_true", help="Print JSON.")
    rp.add_argument("--out", default="kvscope-report.html", help="Where to write the page (kvscope-report.html).")
    lk = sub.add_parser("link", help="Fit tensor-parallel link costs from a TP=1 and a TP=N calibration of one model.")
    lk.add_argument("tp1", help="Calibration of the model at TP=1.")
    lk.add_argument("tpn", help="Calibration of the same model at TP=N, same GPU type.")
    lk.add_argument("--config", required=True, help="The model's config.json.")
    lk.add_argument("--tp", type=int, required=True, help="N.")
    lk.add_argument("--gpu", default="A800", help="GPU type (default: A800).")
    lk.add_argument("--profile", help="`kvscope profile --out` of the TP=N server: splits latency from overhead.")
    lk.add_argument("--out", default="link.json", help="Where to write the constants (link.json).")
    ck = sub.add_parser(
        "check",
        help="Score the twin against `vllm bench serve --save-result` runs you already have "
        "(with --save-detailed: SLO attainment and p90s; without: medians).",
    )
    ck.add_argument("calibration", help="Calibration file of the server the runs were made on.")
    ck.add_argument("runs", nargs="+", help="vllm bench serve result JSON files (one per request rate).")
    ck.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    ck.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    ck.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
    ck.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="The server's batch cap (default: the calibrated server's, found by calibration; else 1024).",
    )
    ck.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="Its token budget (default: the calibrated server's; else 8192).",
    )
    ck.add_argument("--kv-tokens", type=int, help="KV cache size in tokens (default: the calibrated server's).")
    ck.add_argument("--json", action="store_true", help="Print JSON.")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        return _run_twin_check(args)
    if args.cmd == "link":
        return _run_twin_link(args)
    if args.cmd in ("predict", "report", "plan", "advise"):
        if args.demo:
            args.calibration = _demo_calibrations()
            print("demo: three calibrations of Qwen2.5-7B-Instruct on one A800, vLLM 0.32", file=sys.stderr)
        elif not args.calibration:
            parser.error(f"{args.cmd}: give calibration file(s) from `kvscope twin calibrate`, or --demo")

    if args.cmd == "calibrate":
        url = args.target or discover_server()
        if url is None:
            print("kvscope twin: no vLLM or SGLang server found on localhost:8000 or :30000.", file=sys.stderr)
            return 1
        try:
            cal = calibrate(
                url,
                model=args.model,
                max_prompt=args.max_prompt,
                progress=lambda m: print(m, file=sys.stderr),
                require_idle=not args.force,
            )
        except (ConnectionError, ServerBusy) as exc:
            print(f"kvscope twin: {exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("kvscope twin: interrupted", file=sys.stderr)
            return 130
        out = args.out or f"twin-{cal.model.replace('/', '_')}.json"
        Path(out).write_text(json.dumps(cal.to_dict(), indent=1) + "\n", encoding="utf-8")
        print(f"calibrated {cal.model} in {cal.seconds:.0f}s -> {out}")
        print("next:")
        print(f"  kvscope twin predict {out} --input-len N --output-len M --slo-ttft S --slo-tpot S")
        print(f"  kvscope twin report {out} --input-len N --output-len M --out report.html")
        print("  calibrating twice more and passing all three files gives a range and a steadier median"
              " (one calibration varies by about 2%)")  # fmt: skip
        return 0

    if args.cmd in ("report", "plan"):
        return _run_twin_report(args)
    if args.cmd == "advise":
        return _run_twin_advise(args)

    try:
        models = [TwinModel.fit(Calibration.load(f)) for f in args.calibration]
        seqs = [int(x) or models[0].batch_cap or 1024 for x in args.max_num_seqs.split(",") if x.strip()]
        mbts = [
            int(x) or models[0].max_batched_tokens or 8192 for x in args.max_num_batched_tokens.split(",") if x.strip()
        ]
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            burstiness=args.burstiness,
            trace=args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
        models, transfer_note = _transfer(models, args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: error: {exc}", file=sys.stderr)
        return 2
    if transfer_note:
        print(f"kvscope twin: {transfer_note}", file=sys.stderr)
    from kvscope.validation import interval

    try:
        points, factor, trust = _trust(args.validation)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: --validation: {exc}", file=sys.stderr)
        return 2
    rows = []
    for n in seqs:
        for b in mbts:
            spec = EngineSpec(n, b, args.kv_tokens)
            caps = predict_capacities(models, spec, workload, args.slo_ttft, args.slo_tpot, target=args.attain)
            raw = caps[len(caps) // 2]
            warn = cpu_regime_warning(models[0], spec, workload, raw, args.slo_ttft, args.slo_tpot)
            med = raw * factor
            iv = interval(med, points)
            rows.append({"max_num_seqs": n, "max_num_batched_tokens": b, "capacity": med, "simulated": raw,
                         "low": caps[0] * factor, "high": caps[-1] * factor, "warning": warn,
                         "interval_80": list(iv) if iv else None})  # fmt: skip
    from kvscope.report import diagnose

    best = max(rows, key=lambda r: r["capacity"])
    bspec = EngineSpec(best["max_num_seqs"], best["max_num_batched_tokens"], args.kv_tokens)
    limit, why = diagnose(models[len(models) // 2], bspec, workload, best["simulated"], args.slo_ttft, args.slo_tpot)
    if args.json:
        out = {"workload": workload.describe(), "predictions": rows, "correction": factor, "interval_from": trust,
               "limited_by": limit, "why": why}  # fmt: skip
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
        return 0
    print(f"workload: {workload.describe()}; SLO TTFT <= {args.slo_ttft:g}s, TPOT <= {args.slo_tpot * 1000:g}ms "
          f"for {args.attain:.0%} of requests")  # fmt: skip
    for r in rows:
        rng = f"  (range {r['low']:.2f}-{r['high']:.2f})" if len(models) > 1 else ""
        mark = "  <- best" if len(rows) > 1 and r is best else ""
        iv = r["interval_80"]
        ivs = f"  80% interval {iv[0]:.2f}-{iv[1]:.2f}" if iv else ""
        print(f"  max-num-seqs {r['max_num_seqs']:5d}  max-num-batched-tokens {r['max_num_batched_tokens']:6d}: "
              f"{r['capacity']:8.2f} req/s{ivs}{rng}{mark}")  # fmt: skip
        if r["warning"]:
            print(f"    warning: {r['warning']}")
    if factor != 1.0:
        print(f"corrected by x{factor:.3f}, the twin's median error in {trust}")
    if limit != "unknown" or len(why) > 1:
        print(f"limited by: {_LIMIT_NAMES.get(limit, limit)}")
    for sentence in why:
        print(f"  {sentence}")
    spread = "; range = spread across calibrations" if len(models) > 1 else ""
    print(f"interval from {trust}{spread}.")
    print("next: `kvscope twin report` shows what each knob is worth; `kvscope tune` confirms it on the server.")
    return 0


_LIMIT_NAMES = {
    "kv_memory": "KV cache memory",
    "batch_limit": "the batch cap (--max-num-seqs)",
    "throughput": "total token throughput (the server is saturated)",
    "decode_compute": "decode speed (TPOT SLO)",
    "prefill_compute": "prefill queueing (TTFT SLO)",
}


_TRANSFER_HELP = (
    "Carry the calibration over to another model: its config.json (HF format). Needs --from-config, the "
    "calibrated model's config.json. Roofline ratios; works best between models of similar size."
)


def _transfer(models, args):
    """Apply --as-model / --gpu to fitted models; returns (models, note)."""
    tp = getattr(args, "tp", 0) or 0
    if not (getattr(args, "as_model", None) or getattr(args, "gpu", None) or tp):
        return models, ""
    from kvscope.transfer import ModelShape, transfer

    if not args.from_config:
        raise ValueError("--as-model, --gpu and --tp need --from-config: the calibrated model's config.json")
    src = ModelShape.from_config(args.from_config)
    dst = ModelShape.from_config(args.as_model) if args.as_model else src
    from kvscope.transfer import default_link

    link = load_link(args.link) if getattr(args, "link", None) else default_link(args.gpu or args.from_gpu)
    dst_tp = tp or args.from_tp
    out = [transfer(m, src, dst, args.from_gpu, args.gpu, src_tp=args.from_tp, dst_tp=dst_tp, link=link)
           for m in models]  # fmt: skip
    where = f" on {args.gpu or args.from_gpu}" + (f" x TP{dst_tp}" if dst_tp > 1 else "")
    caveat = (
        "" if link.fitted or dst_tp == args.from_tp else "; TP link costs are placeholders (see `kvscope twin link`)"
    )
    note = (f"transferred from {src.name} on {args.from_gpu} x TP{args.from_tp} to {dst.name}{where} by roofline "
            f"ratios: the interval does not cover it{caveat}")  # fmt: skip
    return out, note


def load_link(path: str):
    from kvscope.transfer import Link

    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Link(alpha=float(d["alpha"]), busbw=float(d["busbw"]), tau=float(d["tau"]), fitted=bool(d.get("fitted")))


def _prefix_args(p) -> None:
    p.add_argument("--prefix-len", type=int, default=0,
                   help="Shared prefix: every prompt starts with one of --prefix-groups fixed texts this long "
                   "(a system prompt), counted in --input-len. Exercises the prefix cache.")  # fmt: skip
    p.add_argument("--prefix-groups", type=int, default=1, help="How many different shared prefixes (default: 1).")


def _run_twin_advise(args: argparse.Namespace) -> int:
    from kvscope.report import PREDICT_KW
    from kvscope.transfer import ModelShape, levers, transfer
    from kvscope.tune import Workload
    from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_many, resolve_spec

    if args.demo and not args.from_config:
        args.from_config = str(Path(__file__).resolve().parent / "data" / "qwen2.5-7b-config.json")
    if not args.from_config:
        print("kvscope twin advise: needs --from-config, the calibrated model's config.json", file=sys.stderr)
        return 2
    try:
        cals = [Calibration.load(f) for f in args.calibration]
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            burstiness=args.burstiness,
            trace=args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
        models, note = _transfer([TwinModel.fit(c) for c in cals], args)
        shape = ModelShape.from_config(args.as_model or args.from_config)
        here = args.gpu or args.from_gpu
        opts = levers(shape, here, [g.strip() for g in args.gpus.split(",") if g.strip()])
        variants = []
        tp_now = args.tp or args.from_tp
        from kvscope.transfer import default_link

        link = load_link(args.link) if args.link else default_link(here)
        for label, dst, g, why in opts:
            try:
                ms = [transfer(m, shape, dst, here, g, src_tp=tp_now, dst_tp=tp_now, link=link) for m in models]
                variants.append((label, why, ms, 1))
            except ValueError as exc:
                variants.append((label, str(exc), [], 1))
        tp2 = 2 * tp_now
        why = "per GPU, vs one more replica; experimental: calibrate both to decide" + (
            f" (link measured on {here})"
            if link.fitted and not args.link
            else ""
            if link.fitted
            else "; link costs are placeholders, fit them with `kvscope twin link`"
        )
        try:
            ms = [transfer(m, shape, shape, here, here, src_tp=tp_now, dst_tp=tp2, link=link) for m in models]
            variants.append((f"TP{tp2} instead of {tp2 // tp_now} replicas", why, ms, tp2 // tp_now))
        except ValueError as exc:
            variants.append((f"TP{tp2}", str(exc), [], 1))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: error: {exc}", file=sys.stderr)
        return 2
    if note:
        print(f"kvscope twin: {note}", file=sys.stderr)
    spec = resolve_spec(EngineSpec(args.max_num_seqs, args.max_num_batched_tokens, args.kv_tokens), models[0])
    kw = dict(PREDICT_KW, target=args.attain)
    groups = [models] + [ms for _l, _w, ms, _g in variants]
    jobs = [(m, spec, workload, args.slo_ttft, args.slo_tpot, kw) for ms in groups for m in ms]
    print(f"simulating {len(jobs)} cases", file=sys.stderr)
    res, k = predict_many(jobs), 0
    meds = []
    for ms in groups:
        caps = sorted(res[k : k + len(ms)])
        k += len(ms)
        meds.append((caps[len(caps) // 2], caps[0], caps[-1]) if caps else None)
    base = meds[0][0] if meds[0] else 0.0
    rows = []
    for (label, why, _ms, gpus), m in zip(variants, meds[1:]):
        per = (m[0] / gpus) if m else None  # capacity per GPU of the baseline's GPU count
        rows.append({"lever": label, "capacity": m[0] if m else None, "gpus_x": gpus,
                     "gain": (per / base - 1) if m and base else None,
                     "range": [m[1], m[2]] if m else None, "note": why})  # fmt: skip
    rows.sort(key=lambda r: -(r["gain"] if r["gain"] is not None else -9))
    if args.json:
        out = {"baseline": base, "workload": workload.describe(), "levers": rows}
        sys.stdout.write(json.dumps(out, indent=1) + "\n")
        return 0
    print(f"kvscope twin advise · {shape.name if args.as_model else cals[0].model} on {here} · {workload.describe()}")
    print(f"SLO TTFT <= {args.slo_ttft:g}s, TPOT <= {args.slo_tpot * 1000:g}ms for {args.attain:.0%} of requests")
    print(f"  now                                         {base:7.2f} req/s   (gains are per GPU)")
    for r in rows:
        if r["capacity"] is None:
            print(f"  {r['lever']:<42}  n/a      {r['note']}")
            continue
        gpus = f" on {r['gpus_x']}x the GPUs" if r["gpus_x"] > 1 else ""
        print(f"  {r['lever']:<42}  {r['capacity']:7.2f} req/s  {r['gain']:+5.0%}   {r['note']}{gpus}")
    print(
        "Each lever rescales the calibrated step by its roofline (weight bytes, KV bytes, FLOP/s, memory). "
        "Not yet checked against measured gains: confirm the one you pick with `kvscope ab`."
    )
    return 0


def _run_twin_link(args: argparse.Namespace) -> int:
    from dataclasses import asdict

    from kvscope.transfer import ModelShape, fit_link
    from kvscope.twin import Calibration, TwinModel

    try:
        a, b = (TwinModel.fit(Calibration.load(f))
                for f in (args.tp1, args.tpn))  # fmt: skip
        shape = ModelShape.from_config(args.config)
        comm = None
        if args.profile:
            prof = json.loads(Path(args.profile).read_text(encoding="utf-8"))["points"]
            small = prof[min(prof, key=int)]
            comm = small["by_cat_ms"].get("comm", 0.0) / 1000.0
        link = fit_link(a, b, shape, args.tp, args.gpu, comm)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin link: error: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps({**asdict(link), "tp": args.tp, "gpu": args.gpu}, indent=1) + "\n")
    print(f"TP{args.tp} on {args.gpu}: {link.tau * 1e3:.2f} ms per step + {2 * shape.layers} all-reduces of "
          f"{link.alpha * 1e6:.1f} us + bus {link.busbw / 1e9:.0f} GB/s -> {args.out}")  # fmt: skip
    return 0


def _run_twin_check(args: argparse.Namespace) -> int:
    from kvscope.benchcheck import check_runs, format_checks, load_bench
    from kvscope.twin import Calibration, EngineSpec, TwinModel, resolve_spec

    try:
        model = TwinModel.fit(Calibration.load(args.calibration))
        runs = [load_bench(f) for f in args.runs]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin check: error: {exc}", file=sys.stderr)
        return 2
    spec = resolve_spec(EngineSpec(args.max_num_seqs, args.max_num_batched_tokens, args.kv_tokens), model)
    checks, bracket, caps = check_runs([model], spec, runs, args.slo_ttft, args.slo_tpot, args.attain)
    if args.json:
        out = {
            "runs": [{"file": c.path, "rate": c.rate, "requests": c.n, "measured": c.measured, "twin": c.twin,
                      "agree": c.agree, "notes": c.notes} for c in checks],
            "measured_capacity_bracket": bracket, "twin_capacity": caps[0] if caps else None,
        }  # fmt: skip
        print(json.dumps(out, indent=1))
    else:
        sys.stdout.write(format_checks(checks, bracket, caps, args.slo_ttft, args.slo_tpot))
    return 0


def _run_twin_report(args: argparse.Namespace) -> int:
    from kvscope.report import PREDICT_KW, build_report, render_html
    from kvscope.tune import Workload
    from kvscope.twin import Calibration, EngineSpec, TwinModel, predict_capacities, resolve_spec

    try:
        cals = [Calibration.load(f) for f in args.calibration]
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            burstiness=args.burstiness,
            trace=args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: error: {exc}", file=sys.stderr)
        return 2
    try:
        models, transfer_note = _transfer([TwinModel.fit(c) for c in cals], args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: error: {exc}", file=sys.stderr)
        return 2
    if transfer_note:
        print(f"kvscope twin: {transfer_note}", file=sys.stderr)
    spec = resolve_spec(EngineSpec(args.max_num_seqs, args.max_num_batched_tokens, args.kv_tokens), models[0])
    from kvscope.validation import interval

    try:
        points, factor, trust = _trust(args.validation)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope twin: --validation: {exc}", file=sys.stderr)
        return 2

    def say(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    if args.cmd == "report":
        data = build_report(
            models, cals[0].model, spec, workload, args.slo_ttft, args.slo_tpot, args.attain, say,
            points=points, correction=factor, trust=trust,
        )  # fmt: skip
        Path(args.out).write_text(render_html(data), encoding="utf-8")
        if args.json:
            sys.stdout.write(json.dumps(data, indent=2) + "\n")
        else:
            c = data["capacity"]
            print(f"{c['median']:.2f} req/s predicted ({data['workload']}) -> {args.out}")  # type: ignore[index]
        return 0

    say(f"predicting capacity from {len(models)} calibration(s)")
    caps = predict_capacities(models, spec, workload, args.slo_ttft, args.slo_tpot, target=args.attain, **PREDICT_KW)
    caps = [c * factor for c in caps]
    cap = statistics.median(caps)
    if cap <= 0:
        print("kvscope twin: no rate meets these SLOs on this server.", file=sys.stderr)
        return 1
    usable = cap * (1 - args.headroom)
    replicas = math.ceil(args.peak_rate / usable)
    iv = interval(cap, points)
    replicas_low = math.ceil(args.peak_rate / (iv[0] * (1 - args.headroom))) if iv else None
    gpus = replicas * args.gpus_per_replica
    tok_per_h = cap * args.output_len * 3600  # output tokens per replica-hour at capacity
    cost = args.gpu_hour_cost * args.gpus_per_replica / tok_per_h * 1e6 if args.gpu_hour_cost else None
    plan = {"workload": workload.describe(), "capacity_per_replica": cap, "range": [caps[0], caps[-1]],
            "usable_per_replica": usable, "peak_rate": args.peak_rate, "replicas": replicas, "gpus": gpus,
            "cost_per_million_output_tokens": cost, "interval_80": list(iv) if iv else None,
            "replicas_if_low": replicas_low, "correction": factor}  # fmt: skip
    if args.json:
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return 0
    rng = f" (range {caps[0]:.2f}-{caps[-1]:.2f})" if len(caps) > 1 else ""
    print(f"workload: {workload.describe()}; SLO TTFT <= {args.slo_ttft:g}s, TPOT <= {args.slo_tpot * 1000:g}ms")
    print(f"  one replica sustains {cap:.2f} req/s{rng}; with {args.headroom:.0%} headroom {usable:.2f}")
    print(f"  {args.peak_rate:g} req/s at peak needs {replicas} replica(s), {gpus} GPU(s)")
    if iv and replicas_low and replicas_low > replicas:
        print(f"  at the low end of the 80% interval ({iv[0]:.2f} req/s): {replicas_low} replica(s)")
    if cost is not None:
        print(f"  at capacity: {cost:.3f} per million output tokens ({args.gpu_hour_cost:g} per GPU-hour)")
    print("predicted by the twin (experimental); confirm one replica with `kvscope tune` before buying.")
    return 0


_VALIDATE_EPILOG = """steps:
  kvscope validate plan CAL.json --scenarios s.jsonl --out plan.json   # predict now; commit or share plan.json
  kvscope validate run plan.json http://localhost:8000 --out-dir runs   # measure each scenario (tune, 2 seeds; 4 if soft)
  kvscope validate score plan.json runs --out checks.json              # scorecard; checks.json feeds --validation

A scenario is one JSON object per line: {"key": "A1", "input_len": 1024, "output_len": 256,
"dist": "lognormal", "slo_ttft": 1, "slo_tpot": 0.04}; optional "burstiness", "target".
All scenarios run against the one server you calibrated, with its flags unchanged. The plan
carries a checksum of its predictions, so a plan edited after the fact is refused.
"""


def _run_validate_cmd(argv: Sequence[str]) -> int:
    from kvscope import validation as V

    parser = argparse.ArgumentParser(
        prog="kvscope validate",
        description="Check the twin on your own server: predictions fixed before measuring, then scored.",
        epilog=_VALIDATE_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="Predict every scenario and write the plan.")
    p.add_argument("calibration", nargs="+", help="Calibration file(s) of the server.")
    p.add_argument("--scenarios", required=True, help="JSON lines (or a JSON list) of scenarios.")
    p.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="The server's batch cap (default: the calibrated server's, found by calibration; else 1024).",
    )
    p.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="Its token budget (default: the calibrated server's; else 8192).",
    )
    p.add_argument("--out", default="kvscope-plan.json", help="Plan file (default: kvscope-plan.json).")
    r = sub.add_parser("run", help="Measure every scenario with `kvscope tune` (resumes where it stopped).")
    r.add_argument("plan")
    r.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    r.add_argument("--out-dir", default="kvscope-validate", help="Where tune reports go (kvscope-validate).")
    r.add_argument("--seeds", default="1,2", help="Seeds per scenario (default: 1,2).")
    r.add_argument("--only", help="Comma-separated scenario keys (to split a plan across servers).")
    r.add_argument(
        "--soft-runs",
        type=int,
        default=4,
        help="Measure scenarios the plan marks soft (one run is noisy there) at least N times, "
        "adding seeds after the last of --seeds (4; 0 = off).",
    )
    r.add_argument("--max-duration", type=float, default=90.0, help="Longest window per rate in tune (90).")
    r.add_argument(
        "--confirm-requests",
        type=int,
        default=150,
        help="Adaptive: confirm the answer with windows of at least N arrivals (150; 0 = off).",
    )
    r.add_argument("--client-procs", type=int, default=0, help="Load-generator processes (default: auto).")
    s = sub.add_parser("score", help="Score the plan against the measurements.")
    s.add_argument("plan")
    s.add_argument("runs", help="The run directory.")
    s.add_argument("--out", help="Write the scored checks here, for `twin ... --validation`.")
    s.add_argument("--json", action="store_true", help="Print JSON.")
    args = parser.parse_args(argv)

    def say(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    try:
        if args.cmd == "plan":
            from kvscope.twin import Calibration, EngineSpec, TwinModel

            cals = [Calibration.load(f) for f in args.calibration]
            scen = V.read_scenarios(args.scenarios)
            spec = EngineSpec(args.max_num_seqs, args.max_num_batched_tokens, None)
            say(f"predicting {len(scen)} scenario(s) from {len(cals)} calibration(s)")
            plan = V.make_plan([TwinModel.fit(c) for c in cals], spec, scen, args.calibration, cals[0].model, say)
            Path(args.out).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            print(
                f"plan for {len(scen)} scenario(s) -> {args.out} (predictions sha256 {plan['predictions_sha256'][:12]})"
            )
            print("commit or share it before measuring, so the predictions provably came first.")
            return 0
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        V.check_plan(plan)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope validate: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "run":
        from kvscope.tune import TuneConfig, Workload, default_client_procs, run_tune

        url = args.target or discover_server()
        if url is None:
            print("kvscope validate: no vLLM or SGLang server found on localhost:8000 or :30000.", file=sys.stderr)
            return 1
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        only = {k.strip() for k in (args.only or "").split(",") if k.strip()}
        for sc in plan["scenarios"]:
            if only and sc["key"] not in only:
                continue
            seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
            if sc.get("soft") and seeds and len(seeds) < args.soft_runs:
                say(f"{sc['key']}: soft capacity (one run is noisy there): {args.soft_runs} runs")
                seeds += list(range(max(seeds) + 1, max(seeds) + 1 + args.soft_runs - len(seeds)))
            for seed in seeds:
                f = out / f"{sc['key']}_s{seed}.json"
                if f.exists():
                    continue
                w = Workload(
                    sc["input_len"],
                    sc["output_len"],
                    sc["dist"],
                    seed=seed,
                    burstiness=sc["burstiness"],
                    prefix_len=sc.get("prefix_len", 0),
                    prefix_groups=sc.get("prefix_groups", 1),
                )
                cfg = TuneConfig(slo_ttft=sc["slo_ttft"], slo_tpot=sc["slo_tpot"], attainment_target=sc["target"],
                                 max_duration=args.max_duration, seed=seed,
                                 confirm_requests=args.confirm_requests,
                                 client_procs=args.client_procs or default_client_procs())  # fmt: skip
                say(f"{sc['key']} seed {seed}: {w.describe()}")
                try:
                    rep_ = run_tune(url, w, cfg, progress=say)
                except ConnectionError as exc:
                    print(f"kvscope validate: {exc}", file=sys.stderr)
                    return 1
                f.write_text(json.dumps(rep_.to_dict(), indent=2) + "\n", encoding="utf-8")
                say(f"  sustains {rep_.max_sustainable_rate or 0:.2f} req/s -> {f}")
        print(f"measured -> {out}; now: kvscope validate score {args.plan} {out}")
        return 0
    points, rows = V.score_plan(plan, args.runs)
    if args.out:
        V.save(points, args.out)
    if args.json:
        sys.stdout.write(json.dumps({"rows": rows, "summary": V.summary(points)}, indent=2) + "\n")
    else:
        sys.stdout.write(f"kvscope validate · {plan.get('model')} · plan of {plan['created']}\n")
        sys.stdout.write(V.format_scorecard(rows, points))
        if args.out:
            print(f"checks -> {args.out}; use: kvscope twin report CAL.json --validation {args.out}")
    return 0


_AGENT_EPILOG = """Agent traffic is sessions: each turn resends the context so far plus a tool result, and
prefix caching makes a turn cost only its new tokens while the session stays cached. A
burst can evict enough sessions that every next turn recomputes its whole context, which
keeps the cache full: the server stays degraded after the load falls back (a metastable
trap; arXiv 2611.02543, 2611.13412). This test runs a steady session rate, a surge, and the
steady rate again, and says whether the server came back.

Pick --session-rate the server handles comfortably (the test says so if it does not).
"""


def _run_agent_cmd(argv: Sequence[str]) -> int:
    from kvscope.agent import SessionSpec, format_surge, judge_with_control, run_surge_test

    parser = argparse.ArgumentParser(
        prog="kvscope agent",
        description="Surge-recovery test with agent sessions: does the server recover after a burst?",
        epilog=_AGENT_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    parser.add_argument("--model", help="Model name (default: first from /v1/models).")
    parser.add_argument("--session-rate", type=float, required=True, help="New sessions per second, steady.")
    parser.add_argument("--surge", type=float, default=3.0, help="Session rate multiplier during the surge (3).")
    parser.add_argument("--before", type=float, default=120.0, help="Seconds of steady load first (120).")
    parser.add_argument("--surge-duration", type=float, default=60.0, help="Seconds of surge (60).")
    parser.add_argument("--after", type=float, default=180.0, help="Seconds of steady load after (180).")
    parser.add_argument("--system-len", type=int, default=2000, help="Tokens shared by all sessions (2000).")
    parser.add_argument("--turn-len", type=int, default=400, help="New tokens per turn (400).")
    parser.add_argument("--output-len", type=int, default=200, help="Output tokens per turn (200).")
    parser.add_argument("--turns", type=float, default=8.0, help="Mean turns per session (8).")
    parser.add_argument("--think", type=float, default=2.0, help="Mean seconds between turns (2).")
    parser.add_argument("--max-context", type=int, default=32000, help="Longest context per session (32000).")
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    parser.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--no-control",
        action="store_true",
        help="Skip the control run (same schedule, no surge). Without it a slow overload can look like a trap.",
    )
    parser.add_argument("--out", help="Also write the full JSON report (with a 10 s timeline) here.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of the summary.")
    args = parser.parse_args(argv)
    url = args.target or discover_server()
    if url is None:
        print("kvscope agent: no vLLM or SGLang server found on localhost:8000 or :30000.", file=sys.stderr)
        return 1
    spec = SessionSpec(args.system_len, args.turn_len, args.output_len, args.turns, args.think, args.max_context)

    def run(surge: float):
        return run_surge_test(
            url, spec, args.session_rate, surge, (args.before, args.surge_duration, args.after),
            args.slo_ttft, args.slo_tpot, model=args.model, seed=args.seed,
            progress=lambda m: print(m, file=sys.stderr, flush=True),
        )  # fmt: skip

    try:
        control = None
        if not args.no_control:
            print("control run: the same schedule without the surge", file=sys.stderr, flush=True)
            control = run(1.0)
            time.sleep(min(60.0, args.after / 3))  # let the last sessions finish
            print("surge run", file=sys.stderr, flush=True)
        rep = run(args.surge)
        if control is not None:
            judge_with_control(rep, control)
    except ConnectionError as exc:
        print(f"kvscope agent: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("kvscope agent: interrupted", file=sys.stderr)
        return 130
    data = rep.to_dict()
    if args.out:
        Path(args.out).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(data, indent=2) + "\n" if args.json else "\n" + format_surge(rep))
    return {"trapped": 4, "overloaded": 5}.get(rep.verdict, 0)


def _run_ab_cmd(argv: Sequence[str]) -> int:
    import shlex

    from kvscope.ab import format_ab, run_ab
    from kvscope.tune import TuneConfig, Workload, default_client_procs

    parser = argparse.ArgumentParser(
        prog="kvscope ab",
        description="Is server B better than server A? Starts each command, measures both with the same "
        "workload, SLOs and seeds, and calls a difference only when it beats the run-to-run spread.",
        epilog='example: kvscope ab --a "vllm serve M" --b "vllm serve M --kv-cache-dtype fp8" --repeats 2',
    )
    parser.add_argument("--a", required=True, help="Server command A (quoted).")
    parser.add_argument("--b", required=True, help="Server command B (quoted).")
    parser.add_argument("--repeats", type=int, default=2, help="Runs per side (2; order A B B A).")
    parser.add_argument(
        "--parallel", action="store_true", help="Run A and B at the same time (separate GPUs and ports)."
    )
    parser.add_argument("--slo-ttft", type=float, default=2.0, help="TTFT SLO in seconds (default: 2).")
    parser.add_argument("--slo-tpot", type=float, default=0.1, help="Time-per-output-token SLO in s (default: 0.1).")
    parser.add_argument("--target", dest="attain", type=float, default=0.9, help="SLO attainment target (0.9).")
    parser.add_argument("--input-len", type=int, default=512, help="Mean prompt length in tokens (default: 512).")
    parser.add_argument("--output-len", type=int, default=128, help="Mean output length in tokens (default: 128).")
    parser.add_argument("--dist", choices=["fixed", "lognormal"], default="fixed", help="Length distribution.")
    parser.add_argument("--burstiness", type=float, default=1.0, help="CV of inter-arrival times (1 = Poisson).")
    _prefix_args(parser)
    parser.add_argument("--dataset", help="JSONL prompts ({prompt, max_tokens} or ShareGPT conversations).")
    parser.add_argument("--trace", help="Replay a request trace (Mooncake JSONL, BurstGPT CSV).")
    parser.add_argument("--duration", type=float, help="Fixed measured seconds per rate (default: adaptive).")
    parser.add_argument("--max-duration", type=float, default=90.0, help="Adaptive: longest window per rate (90).")
    parser.add_argument("--warmup", type=float, default=3.0, help="Minimum unmeasured seconds per rate (3).")
    parser.add_argument("--client-procs", type=int, help="Processes sending requests (default: up to 8).")
    parser.add_argument("--ready-timeout", type=float, default=900.0, help="Seconds to wait for startup (900).")
    parser.add_argument("--log-dir", default="kvscope-ab", help="Server logs (./kvscope-ab).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed of the first repeat (0).")
    parser.add_argument("--out", help="Write the full JSON result (every run's tune report) here.")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        workload = Workload(
            args.input_len,
            args.output_len,
            args.dist,
            args.dataset,
            args.seed,
            args.burstiness,
            args.trace,
            prefix_len=args.prefix_len,
            prefix_groups=args.prefix_groups,
        )
    except (ValueError, OSError) as exc:
        print(f"kvscope ab: error: {exc}", file=sys.stderr)
        return 2
    cfg = TuneConfig(
        slo_ttft=args.slo_ttft,
        slo_tpot=args.slo_tpot,
        attainment_target=args.attain,
        duration=args.duration or 15.0,
        adaptive=args.duration is None,
        max_duration=args.max_duration,
        warmup=args.warmup,
        seed=args.seed,
        client_procs=args.client_procs or default_client_procs(),
    )
    try:
        res = run_ab(
            shlex.split(args.a), shlex.split(args.b), workload, cfg, args.repeats, args.parallel,
            Path(args.log_dir), args.ready_timeout, progress=lambda m: print(m, file=sys.stderr, flush=True),
        )  # fmt: skip
    except KeyboardInterrupt:
        print("kvscope ab: interrupted", file=sys.stderr)
        return 130
    if args.out:
        Path(args.out).write_text(json.dumps(res.to_dict(), indent=2) + "\n", encoding="utf-8")
    sys.stdout.write("\n" + format_ab(res))
    return {"b_better": 0, "no_difference": 0, "a_better": 3, "failed": 1}[res.verdict]


def _run_headroom_cmd(argv: Sequence[str]) -> int:
    from kvscope.headroom import CapacityModel, format_headroom, infer_workload, watch
    from kvscope.twin import Calibration, EngineSpec, TwinModel

    parser = argparse.ArgumentParser(
        prog="kvscope headroom",
        description="How much more traffic a running server takes under your SLOs, from its live /metrics "
        "and a twin calibration: no load test.",
    )
    parser.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    parser.add_argument("--twin", nargs="+", metavar="CAL", help="Twin calibration(s) of this model on this GPU.")
    parser.add_argument("--slo-ttft", type=float, default=1.0, help="TTFT SLO in seconds (default: 1).")
    parser.add_argument("--slo-tpot", type=float, default=0.05, help="TPOT SLO in seconds (default: 0.05).")
    parser.add_argument("--attain", type=float, default=0.9, help="Share of requests that must meet them (0.9).")
    parser.add_argument(
        "--window", type=float, help="Seconds of live traffic to read (default: 60, or 300 with --prometheus)."
    )
    parser.add_argument(
        "--prometheus",
        metavar="URL",
        help="Read a whole fleet of vLLM replicas from this Prometheus server instead of one /metrics.",
    )
    parser.add_argument(
        "--selector", default="", help="With --prometheus: label matchers for the fleet, e.g. 'model_name=\"m\"'."
    )
    parser.add_argument("--by", default="pod", help="With --prometheus: the label that names a replica (pod).")
    parser.add_argument("--step", type=float, default=15.0, help="With --prometheus: query step, s (15).")
    parser.add_argument(
        "--keep", type=float, default=0.2, help="With --prometheus: spare capacity to keep when sizing (0.2)."
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="The server's --max-num-seqs (default: the calibrated server's, found by calibration; else 1024).",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="The server's --max-num-batched-tokens (default: the calibrated server's; else 8192).",
    )
    parser.add_argument("--kv-tokens", type=float, help="KV cache tokens (default: the calibrated server's).")
    parser.add_argument("--validation", help=_VALIDATION_HELP)
    parser.add_argument("--watch", action="store_true", help="Repeat every window until Ctrl-C.")
    parser.add_argument(
        "--online",
        action="store_true",
        help="Correct the calibration from live traffic: scale decode by live / simulated mean TPOT, smoothed "
        "over windows (one server; best with --watch).",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON.")
    args = parser.parse_args(argv)
    if args.window is None:
        args.window = 300.0 if args.prometheus else 60.0
    url = args.prometheus or args.target or discover_server()
    if url is None:
        print("kvscope headroom: no vLLM server found on localhost:8000 or :30000.", file=sys.stderr)
        return 1
    try:
        models = [TwinModel.fit(Calibration.load(f)) for f in (args.twin or [])]
        points, factor, _desc = _trust(args.validation)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"kvscope headroom: error: {exc}", file=sys.stderr)
        return 2
    spec = EngineSpec(args.max_num_seqs, args.max_num_batched_tokens, args.kv_tokens)
    if args.online and args.prometheus:
        parser.error("--online corrects one server's calibration; it does not apply to --prometheus fleets")
    capacity = CapacityModel(models, spec, args.slo_ttft, args.slo_tpot, args.attain, factor, points, args.online)

    if args.prometheus:
        return _fleet_headroom(args, capacity)
    if not args.json:
        print(f"kvscope headroom: reading {args.window:.0f}s of traffic from {url}", file=sys.stderr, flush=True)
    code = 0
    try:
        while True:
            samples = watch(url, args.window)
            w = infer_workload(samples, args.slo_ttft, args.slo_tpot)
            if w is None:
                print("kvscope headroom: no finished requests in the window; is the server getting traffic?",
                      file=sys.stderr)  # fmt: skip
                code = 1
            else:
                h = capacity.assess(w)
                sys.stdout.write(json.dumps(h.to_dict()) + "\n" if args.json else "\n" + format_headroom(h))
                sys.stdout.flush()
                code = {"tight": 6, "over": 7}.get(h.verdict, 0)
            if not args.watch:
                return code
    except KeyboardInterrupt:
        return code
    except (OSError, ValueError) as exc:
        print(f"kvscope headroom: {exc}", file=sys.stderr)
        return 1


def _fleet_headroom(args: argparse.Namespace, capacity) -> int:
    import time

    from kvscope.fleet import fleet_headroom, format_fleet

    code = 0
    try:
        while True:
            f = fleet_headroom(args.prometheus, args.selector, args.by, args.window, args.step, capacity,
                               args.slo_ttft, args.slo_tpot, keep=args.keep)  # fmt: skip
            if not f.replicas:
                print(f"kvscope headroom: no series carry the label {args.by!r}; set --by (pod, instance, ...)",
                      file=sys.stderr)  # fmt: skip
                return 1
            sys.stdout.write(json.dumps(f.to_dict()) + "\n" if args.json else "\n" + format_fleet(f))
            sys.stdout.flush()
            code = {"tight": 6, "over": 7}.get(f.verdict, 0)
            if not args.watch:
                return code
            time.sleep(args.window)
    except KeyboardInterrupt:
        return code
    except (OSError, ValueError) as exc:
        print(f"kvscope headroom: {exc}", file=sys.stderr)
        return 1


def _run_profile_cmd(argv: Sequence[str]) -> int:
    from kvscope.profile import ProfileReport, analyze, format_report, load_trace, run_profile

    parser = argparse.ArgumentParser(
        prog="kvscope profile",
        description="Where a decode step's time goes, at several batch sizes: GEMM, attention, communication, "
        "sampling, and GPU idle (the CPU's share). Uses vLLM's own torch profiler.",
        epilog='The server must run with --profiler-config \'{"profiler": "torch", "torch_profiler_dir": '
        '"/traces", "torch_profiler_with_stack": false, "ignore_frontend": true}\', with /traces readable '
        "here as --trace-dir. Or analyse traces you already have: kvscope profile --trace FILE.",
    )
    parser.add_argument("target", nargs="?", help="Server base URL (default: auto-detect).")
    parser.add_argument("--trace-dir", help="The server's torch_profiler_dir, as seen from here.")
    parser.add_argument("--batch", default="1,8,32,128", help="Batch sizes to profile (default: 1,8,32,128).")
    parser.add_argument("--input-len", type=int, default=512, help="Prompt length in tokens (default: 512).")
    parser.add_argument("--seconds", type=float, default=1.5, help="Seconds profiled per batch (default: 1.5).")
    parser.add_argument("--trace", nargs="+", help="Analyse existing trace file(s) instead of capturing.")
    parser.add_argument("--out", help="Write the breakdown as JSON here.")
    parser.add_argument(
        "--twin",
        metavar="CAL",
        help="A twin calibration of the same model: compare its step time with the profiled one.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON.")
    args = parser.parse_args(argv)
    try:
        if args.trace:
            pts = {}
            for i, f in enumerate(args.trace):
                bd = analyze(load_trace(f))
                if bd is None:
                    print(f"kvscope profile: {f}: no GPU kernels in the trace", file=sys.stderr)
                    return 1
                pts[int(bd.batch_seen) if bd.batch_seen and int(bd.batch_seen) not in pts else i] = bd
            rep = ProfileReport("(from traces)", args.input_len, pts, dict(enumerate(args.trace)))
        else:
            if not args.trace_dir:
                parser.error("give --trace-dir (the server's torch_profiler_dir), or --trace FILE")
            url = args.target or discover_server()
            if url is None:
                print("kvscope profile: no vLLM server found on localhost:8000.", file=sys.stderr)
                return 1
            batches = [int(x) for x in args.batch.split(",") if x.strip()]
            rep = run_profile(url.rstrip("/"), args.trace_dir, batches, args.input_len, args.seconds,
                              log=lambda m: print(m, file=sys.stderr))  # fmt: skip
    except (OSError, ValueError, ConnectionError) as exc:
        print(f"kvscope profile: {exc}", file=sys.stderr)
        return 1
    if args.out:
        Path(args.out).write_text(json.dumps(rep.to_dict(), indent=1) + "\n", encoding="utf-8")
    split = None
    if args.twin:
        from kvscope.profile import twin_check
        from kvscope.twin import Calibration, TwinModel

        try:
            cal = Calibration.load(args.twin)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"kvscope profile: error: {exc}", file=sys.stderr)
            return 2
        split = twin_check(rep.points, TwinModel.fit(cal), rep.prompt_len)
    if args.json:
        d = rep.to_dict()
        if split:
            d["twin_check"] = [dict(zip(("batch", "profiled_ms", "twin_ms", "api_server_ms"), r)) for r in split]
        sys.stdout.write(json.dumps(d, indent=1) + "\n")
    else:
        sys.stdout.write(format_report(rep, split))
    return 0


def _run_exporter_cmd(argv: Sequence[str]) -> int:
    from kvscope.exporter import Exporter, serve

    parser = argparse.ArgumentParser(
        prog="kvscope exporter",
        description="Serve kvscope's diagnosis (windowed prefix hit rate, status, prefix-cache trap flag, "
        "spec-decode acceptance) as Prometheus metrics on /metrics.",
    )
    parser.add_argument("target", nargs="?", help="Engine base URL (default: auto-detect).")
    parser.add_argument("--port", type=int, default=9400, help="Port to serve on (default: 9400).")
    parser.add_argument("--host", default="0.0.0.0", help="Address to bind (default: 0.0.0.0).")  # nosec B104
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between engine scrapes (5).")
    parser.add_argument(
        "--twin", nargs="+", metavar="CAL", help="Twin calibration(s): also export capacity and headroom."
    )
    parser.add_argument("--slo-ttft", type=float, default=1.0, help="With --twin: TTFT SLO in seconds (1).")
    parser.add_argument("--slo-tpot", type=float, default=0.05, help="With --twin: TPOT SLO in seconds (0.05).")
    parser.add_argument("--window", type=float, default=60.0, help="With --twin: seconds of traffic per estimate.")
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=0,
        help="With --twin: the server's batch cap (default: the calibrated server's).",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=0,
        help="With --twin: its token budget (default: the calibrated server's).",
    )
    parser.add_argument(
        "--prometheus",
        metavar="URL",
        help="Fleet mode: read every vLLM replica from this Prometheus server and export fleet headroom and "
        "kvscope_fleet_replicas_needed (for KEDA) instead of one engine's metrics. Needs --twin.",
    )
    parser.add_argument("--selector", default="", help="Fleet mode: label matchers, e.g. 'model_name=\"m\"'.")
    parser.add_argument("--by", default="pod", help="Fleet mode: the label that names a replica (pod).")
    parser.add_argument("--keep", type=float, default=0.2, help="Fleet mode: spare capacity to keep (0.2).")
    parser.add_argument(
        "--online", action="store_true", help="With --twin, one server: correct the calibration from live TPOT."
    )
    args = parser.parse_args(argv)
    if args.online and args.prometheus:
        parser.error("--online corrects one server's calibration; it does not apply to --prometheus fleets")
    if args.prometheus and not args.twin:
        parser.error("--prometheus needs --twin: fleet headroom is the twin's capacity against live traffic")
    url = args.prometheus or args.target or discover_server()
    if url is None:
        print("kvscope exporter: no vLLM or SGLang server found on localhost:8000 or :30000.", file=sys.stderr)
        return 1
    capacity = None
    if args.twin:
        from kvscope.headroom import CapacityModel
        from kvscope.twin import Calibration, EngineSpec, TwinModel

        try:
            models = [TwinModel.fit(Calibration.load(f)) for f in args.twin]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"kvscope exporter: --twin: {exc}", file=sys.stderr)
            return 2
        spec = EngineSpec(args.max_num_seqs, args.max_num_batched_tokens)
        capacity = CapacityModel(models, spec, args.slo_ttft, args.slo_tpot, online=args.online)
    if args.prometheus:
        from kvscope.fleet import FleetExporter

        window = 300.0 if args.window == 60.0 else args.window
        exp = FleetExporter(url, args.selector, args.by, capacity, window, interval=max(args.interval, 30.0),
                            keep=args.keep)  # fmt: skip
        srv = serve(exp, args.host, args.port)  # type: ignore[arg-type]
    else:
        srv = serve(Exporter(url, args.interval, capacity, args.window), args.host, args.port)
    shown = "localhost" if args.host in ("0.0.0.0", "::") else args.host  # nosec B104
    page = f"http://{shown}:{args.port}/api/state" if args.prometheus else f"http://{shown}:{args.port}/"
    print(f"kvscope exporter: {url}\n  {'state' if args.prometheus else 'live page':<10}  {page}\n  Prometheus  http://{shown}:{args.port}/metrics",
          file=sys.stderr)  # fmt: skip
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
    return 0


_COMMANDS = ("autotune", "profile", "tune", "validate", "agent", "ab", "headroom", "exporter", "compare", "twin",
             "prefix-xray", "proxy", "mcp")  # fmt: skip


def _did_you_mean(word: str) -> Optional[str]:
    """A close command name for a bare word that is not a URL, host or flag, else None."""
    if word.startswith("-") or any(c in word for c in ":/.") or word == "localhost":
        return None
    import difflib

    close = difflib.get_close_matches(word, _COMMANDS, n=1, cutoff=0.6)
    return close[0] if close else None


# Features that are unvalidated or failed their own validation. They still run, but only with
# --experimental, so nobody acts on them by accident. Each says why, and where the evidence is.
_EXPERIMENTAL_CMDS = {
    "agent": "its pre-registered test failed (docs/validation/agent-trap-results.md): it called a server trapped with no surge",
    "proxy": "a diagnostic proxy in the request path; prefer `kvscope prefix-xray` on logged prompts",
    "mcp": "an MCP wrapper around the dashboard and prefix-xray; no validation of its own",
}
_EXPERIMENTAL_TWIN = {
    "advise": "GPU, fp8 and TP gains are roofline estimates, not yet checked against measured gains",
    "link": "TP link fitting feeds --tp transfer, which failed its test (docs/validation/tp)",
}
_EXPERIMENTAL_FLAGS = {
    "twin": {
        "--gpu": "carrying a calibration to another GPU is not validated; calibrate on that GPU",
        "--tp": "carrying a calibration to another TP size is 13-16% off and called TP vs replicas wrong "
        "(docs/validation/tp); calibrate the TP server directly (4.6%)",
        "--from-tp": "see --tp",
        "--link": "see --tp",
        "--trace": "trace replay in the twin is not validated yet; `kvscope tune --trace` measures it",
    },
    "headroom": {"--online": "the live TPOT correction has not been tested on a real server"},
    "exporter": {"--online": "the live TPOT correction has not been tested on a real server"},
}


def _experimental_gate(args: List[str]) -> Tuple[List[str], Optional[str]]:
    """(args without --experimental, None) if allowed, else (args, why it is gated)."""
    on = "--experimental" in args
    rest = [a for a in args if a != "--experimental"]
    if on or not rest:
        return rest, None
    cmd = rest[0]
    if cmd in _EXPERIMENTAL_CMDS:
        return rest, f"`kvscope {cmd}`: {_EXPERIMENTAL_CMDS[cmd]}"
    if cmd == "twin" and len(rest) > 1 and rest[1] in _EXPERIMENTAL_TWIN:
        return rest, f"`kvscope twin {rest[1]}`: {_EXPERIMENTAL_TWIN[rest[1]]}"
    for flag, why in _EXPERIMENTAL_FLAGS.get(cmd, {}).items():
        if any(a == flag or a.startswith(flag + "=") for a in rest):
            return rest, f"{flag}: {why}"
    return rest, None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list, gated = _experimental_gate(list(sys.argv[1:] if argv is None else argv))
    if gated:
        print(f"kvscope: experimental. {gated}.\nAdd --experimental to run it anyway.", file=sys.stderr)
        return 2
    if args_list:
        if args_list[0] == "autotune":
            return _run_autotune_cmd(args_list[1:])
        if args_list[0] == "tune":
            return _run_tune_cmd(args_list[1:])
        if args_list[0] == "validate":
            return _run_validate_cmd(args_list[1:])
        if args_list[0] == "agent":
            return _run_agent_cmd(args_list[1:])
        if args_list[0] == "ab":
            return _run_ab_cmd(args_list[1:])
        if args_list[0] == "headroom":
            return _run_headroom_cmd(args_list[1:])
        if args_list[0] == "exporter":
            return _run_exporter_cmd(args_list[1:])
        if args_list[0] == "profile":
            return _run_profile_cmd(args_list[1:])
        if args_list[0] == "compare":
            return _run_compare_cmd(args_list[1:])
        if args_list[0] == "twin":
            return _run_twin_cmd(args_list[1:])
        if args_list[0] == "prefix-xray":
            return _run_prefix_xray_cmd(args_list[1:])
        if args_list[0] == "proxy":
            return _run_proxy_cmd(args_list[1:])
        if args_list[0] == "mcp":
            return run_mcp_server()
        hint = _did_you_mean(args_list[0])
        if hint:
            print(f"kvscope: unknown command {args_list[0]!r}; did you mean `kvscope {hint}`?", file=sys.stderr)
            return 2
    return _run_monitor_cmd(args_list)


if __name__ == "__main__":
    sys.exit(main())
