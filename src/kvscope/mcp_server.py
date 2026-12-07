"""Zero-dependency JSON-RPC 2.0 stdio MCP server for kvscope.

Run via:
    kvscope mcp
    python -m kvscope.mcp_server
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict, List, Optional, TextIO

from kvscope import __version__
from kvscope.prefix_xray import analyze_prompts
from kvscope.scraper import DemoWorkloadGenerator, MetricsScraper

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "check_prefix_stability",
        "description": (
            "Run kvscope prefix-xray on 2+ prompts or OpenAI chat JSON payloads to find the "
            "exact byte/token offset where 1-token jitter (timestamps, request IDs, reordered "
            "JSON tool schemas, whitespace drift) silently invalidates KV prefix caching."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompts": {
                    "type": "array",
                    "minItems": 2,
                    "description": "List of 2+ prompt strings or OpenAI chat JSON objects.",
                    "items": {},
                },
                "model_params_b": {
                    "type": "number",
                    "default": 70.0,
                    "description": "Model parameter count in billions for FLOP waste estimation.",
                },
                "prefill_tok_per_sec": {
                    "type": "number",
                    "default": 4000.0,
                    "description": "Estimated prefill throughput in tokens/sec for TTFT waste estimation.",
                },
            },
            "required": ["prompts"],
        },
    },
    {
        "name": "inspect_kv_metrics",
        "description": (
            "Scrape live Prometheus /metrics from a vLLM, SGLang, or paged-infer server "
            "(or pass url='demo' for a deterministic workload replay snapshot) and return "
            "KV-cache utilization (per engine replica), prefix-cache hit rate, preemption rate, KV tier stats, and "
            "plain-language hints with the next step to take."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "default": "http://localhost:8000",
                    "description": "Base server URL or /metrics endpoint, or 'demo' for replay.",
                },
                "engine": {
                    "type": "string",
                    "enum": ["vllm", "sglang"],
                    "default": "vllm",
                    "description": "Engine profile to simulate when url='demo'.",
                },
            },
        },
    },
]


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_request(request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process a single JSON-RPC 2.0 MCP request."""
    if not isinstance(request, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if not isinstance(method, str):
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")

    if req_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "kvscope", "version": __version__},
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}

        if tool_name == "check_prefix_stability":
            prompts = arguments.get("prompts")
            if not isinstance(prompts, list) or len(prompts) < 2:
                return _jsonrpc_error(req_id, -32602, "check_prefix_stability requires 'prompts' list with >= 2 items")
            try:
                report = analyze_prompts(
                    prompts,
                    model_params_b=float(arguments.get("model_params_b", 70.0)),
                    prefill_tok_per_sec=float(arguments.get("prefill_tok_per_sec", 4000.0)),
                )
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(report.to_dict(), indent=2)}],
                        "isError": False,
                    },
                )
            except Exception as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                )

        if tool_name == "inspect_kv_metrics":
            url = str(arguments.get("url", "http://localhost:8000"))
            engine = str(arguments.get("engine", "vllm"))
            try:
                if url.lower() == "demo":
                    gen = DemoWorkloadGenerator(engine=engine)
                    for _ in range(6):  # advance to the eventful part of the script
                        snap = gen.next_snapshot()
                else:
                    # Two scrapes a second apart, so rates are measured over a real interval.
                    scraper = MetricsScraper(url)
                    scraper.scrape()
                    time.sleep(1.0)
                    snap = scraper.scrape()
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(snap.to_dict(), indent=2)}],
                        "isError": False,
                    },
                )
            except Exception as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                )

        return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")

    if req_id is None:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def run_mcp_server(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    """Run the stdio JSON-RPC 2.0 MCP server loop until EOF."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: Optional[Dict[str, Any]] = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            resp = handle_request(request)

        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()

    return 0


if __name__ == "__main__":
    sys.exit(run_mcp_server())
