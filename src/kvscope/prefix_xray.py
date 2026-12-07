"""prefix-xray: Silent KV-cache prefix-miss diagnostic engine for LLM prompts & chat payloads."""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Approximate BPE-style tokenizer (zero-dependency): splits words, numbers, punctuation, whitespace.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]|\s+")

_ISO_TS_RE = re.compile(
    r"\b20\d{2}[-/]\d{2}[-/]\d{2}(?:[T\s]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_TIME_LABEL_RE = re.compile(
    r"\b(?:current\s+time|timestamp|utc|gmt|now|date)\b", re.IGNORECASE
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
_REQ_ID_RE = re.compile(
    r"\b(?:req(?:uest)?[_-]?id|trace[_-]?id|session[_-]?id|span[_-]?id|correlation[_-]?id)\b"
    r"|\breq_[A-Za-z0-9]{6,}\b",
    re.IGNORECASE,
)


@dataclass
class XRayReport:
    prompt_count: int
    total_chars_a: int
    total_chars_b: int
    total_tokens_a: int
    total_tokens_b: int
    lcp_chars: int
    lcp_tokens: int
    shared_prefix_ratio: float
    divergence_byte_offset: int
    divergence_token_offset: int
    divergence_context_a: str
    divergence_context_b: str
    culprit_category: str
    culprit_explanation: str
    fix_suggestion: str
    wasted_prefill_tokens: int
    estimated_wasted_ttft_ms: float
    estimated_wasted_tflops: float
    unified_diff: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_count": self.prompt_count,
            "total_chars_a": self.total_chars_a,
            "total_chars_b": self.total_chars_b,
            "total_tokens_a": self.total_tokens_a,
            "total_tokens_b": self.total_tokens_b,
            "lcp_chars": self.lcp_chars,
            "lcp_tokens": self.lcp_tokens,
            "shared_prefix_ratio": round(self.shared_prefix_ratio, 4),
            "divergence_byte_offset": self.divergence_byte_offset,
            "divergence_token_offset": self.divergence_token_offset,
            "divergence_context_a": self.divergence_context_a,
            "divergence_context_b": self.divergence_context_b,
            "culprit_category": self.culprit_category,
            "culprit_explanation": self.culprit_explanation,
            "fix_suggestion": self.fix_suggestion,
            "wasted_prefill_tokens": self.wasted_prefill_tokens,
            "estimated_wasted_ttft_ms": round(self.estimated_wasted_ttft_ms, 2),
            "estimated_wasted_tflops": round(self.estimated_wasted_tflops, 4),
            "unified_diff": self.unified_diff,
        }


def tokenize_approx(text: str) -> List[str]:
    """Zero-dependency approximate tokenizer preserving exact character coverage."""
    return _TOKEN_RE.findall(text)


def _try_parse_json(item: Union[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        stripped = item.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def serialize_prompt(item: Union[str, Dict[str, Any]]) -> str:
    """Convert raw text or an OpenAI chat JSON payload into a deterministic prompt stream.

    Preserves exact key/tool order because key or tool reordering silently invalidates
    prefix KV caches in vLLM APC and SGLang RadixAttention.
    """
    parsed = _try_parse_json(item)
    if parsed is None:
        return str(item)

    parts: List[str] = []
    if "tools" in parsed and isinstance(parsed["tools"], list):
        parts.append("<|tools|>\n" + json.dumps(parsed["tools"], indent=2, sort_keys=False))
    if "messages" in parsed and isinstance(parsed["messages"], list):
        for msg in parsed["messages"]:
            if isinstance(msg, dict):
                role = msg.get("role", "unknown")
                content = msg.get("content", "")
                if not isinstance(content, str):
                    content = json.dumps(content, sort_keys=False)
                parts.append(f"<|{role}|>\n{content}")
            else:
                parts.append(str(msg))
    if parts:
        return "\n".join(parts)
    return json.dumps(parsed, indent=2, sort_keys=False)


def _lcp_str(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _lcp_tokens(toks_a: Sequence[str], toks_b: Sequence[str]) -> int:
    limit = min(len(toks_a), len(toks_b))
    i = 0
    while i < limit and toks_a[i] == toks_b[i]:
        i += 1
    return i


def _has_reordered_tools_or_keys(
    raw_a: Union[str, Dict[str, Any]], raw_b: Union[str, Dict[str, Any]]
) -> bool:
    obj_a = _try_parse_json(raw_a)
    obj_b = _try_parse_json(raw_b)
    if obj_a is None or obj_b is None:
        return False

    # Check if tools list has identical elements in different order or reordered schema keys
    tools_a = obj_a.get("tools")
    tools_b = obj_b.get("tools")
    if isinstance(tools_a, list) and isinstance(tools_b, list) and len(tools_a) == len(tools_b):
        raw_dump_a = json.dumps(tools_a, sort_keys=False)
        raw_dump_b = json.dumps(tools_b, sort_keys=False)
        if raw_dump_a != raw_dump_b:
            norm_a = sorted(json.dumps(t, sort_keys=True) for t in tools_a)
            norm_b = sorted(json.dumps(t, sort_keys=True) for t in tools_b)
            if norm_a == norm_b:
                return True

    # General JSON object with identical sorted representation but different key order
    if json.dumps(obj_a, sort_keys=False) != json.dumps(obj_b, sort_keys=False):
        if json.dumps(obj_a, sort_keys=True) == json.dumps(obj_b, sort_keys=True):
            return True

    return False


def _diagnose_culprit(
    raw_a: Union[str, Dict[str, Any]],
    raw_b: Union[str, Dict[str, Any]],
    text_a: str,
    text_b: str,
    lcp_chars: int,
) -> Tuple[str, str, str]:
    if text_a == text_b:
        return (
            "identical",
            "Prompts are byte-for-byte identical (100% KV prefix-cache hit).",
            "No action needed — prefix caching is optimal.",
        )

    if _has_reordered_tools_or_keys(raw_a, raw_b):
        return (
            "reordered_json_tools",
            (
                "JSON tool schemas or object keys are semantically identical but serialized "
                "in a different order, busting the KV prefix hash before the conversation begins."
            ),
            (
                "Sort tool definitions by name and serialize tool schemas with `sort_keys=True` "
                "before sending requests to vLLM / SGLang."
            ),
        )

    start = max(0, lcp_chars - 48)
    end_a = min(len(text_a), lcp_chars + 64)
    end_b = min(len(text_b), lcp_chars + 64)
    win_a = text_a[start:end_a]
    win_b = text_b[start:end_b]

    if (_ISO_TS_RE.search(win_a) and _ISO_TS_RE.search(win_b)) or (
        _TIME_LABEL_RE.search(win_a) and _TIME_LABEL_RE.search(win_b)
    ):
        return (
            "timestamp_jitter",
            (
                "A volatile timestamp or clock string appears inside the shared prefix, "
                "invalidating every downstream KV-cache block for every request."
            ),
            (
                "Remove per-second timestamps from the system prompt (or move dynamic date/time "
                "into the final user turn, or quantize to day/hour buckets)."
            ),
        )

    if (_UUID_RE.search(win_a) and _UUID_RE.search(win_b)) or (
        _REQ_ID_RE.search(win_a) and _REQ_ID_RE.search(win_b)
    ):
        return (
            "request_id_or_uuid",
            (
                "A per-request UUID / request_id / trace_id is embedded early in the prompt, "
                "forcing full KV prefill recomputation on every call."
            ),
            (
                "Pass request/trace IDs via HTTP headers (`X-Request-Id`) or API metadata "
                "instead of injecting them into the prompt prefix."
            ),
        )

    # Check if divergence is purely whitespace / trailing spaces / newline formatting
    tail_a = text_a[lcp_chars : lcp_chars + 80]
    tail_b = text_b[lcp_chars : lcp_chars + 80]
    if re.sub(r"\s+", " ", tail_a).strip() == re.sub(r"\s+", " ", tail_b).strip() and (
        re.sub(r"\s+", " ", text_a).strip() == re.sub(r"\s+", " ", text_b).strip()
        or tail_a[:1].isspace()
        or tail_b[:1].isspace()
    ):
        return (
            "whitespace_drift",
            (
                "Trailing whitespace, double spaces, or newline differences diverge the token "
                "stream even though the semantic text matches."
            ),
            (
                "Normalize prompt templates (strip trailing spaces, standardize LF newlines) "
                "prior to tokenization."
            ),
        )

    prefix_so_far = text_a[:lcp_chars]
    if "<|system|>" in prefix_so_far and "<|user|>" not in prefix_so_far:
        return (
            "dynamic_system_prompt",
            (
                "The system prompt mutates between turns/requests, busting the shared prefix "
                "before any few-shot examples or RAG documents are reached."
            ),
            (
                "Keep the system prompt static and move per-user or per-session variables to "
                "the end of the prompt (after static instructions and shared context)."
            ),
        )

    return (
        "content_divergence",
        (
            f"Prompts diverge at character {lcp_chars}, invalidating the remaining uncached "
            "suffix tokens."
        ),
        (
            "Place static instructions, tool schemas, and shared RAG context at the very start "
            "of the prompt, and append dynamic per-request fields at the end."
        ),
    )


def analyze_prompts(
    prompts: Sequence[Union[str, Dict[str, Any]]],
    model_params_b: float = 70.0,
    prefill_tok_per_sec: float = 4000.0,
) -> XRayReport:
    """Analyze 2+ prompts (strings or OpenAI chat JSON dicts) for silent KV prefix misses."""
    if len(prompts) < 2:
        raise ValueError("prefix-xray requires at least 2 prompts to compare.")

    serialized = [serialize_prompt(p) for p in prompts]
    tokenized = [tokenize_approx(s) for s in serialized]

    # Compare Prompt 0 against the earliest-diverging peer across all provided prompts
    best_idx = 1
    min_lcp_chars = _lcp_str(serialized[0], serialized[1])
    for idx in range(2, len(serialized)):
        cand = _lcp_str(serialized[0], serialized[idx])
        if cand < min_lcp_chars:
            min_lcp_chars = cand
            best_idx = idx

    text_a = serialized[0]
    text_b = serialized[best_idx]
    toks_a = tokenized[0]
    toks_b = tokenized[best_idx]

    lcp_chars = min_lcp_chars
    lcp_tokens = _lcp_tokens(toks_a, toks_b)
    div_byte = len(text_a[:lcp_chars].encode("utf-8"))

    denom_toks = max(1, min(len(toks_a), len(toks_b)))
    shared_ratio = lcp_tokens / denom_toks

    wasted_tokens = max(0, len(toks_b) - lcp_tokens)
    wasted_ttft_ms = (
        (wasted_tokens / prefill_tok_per_sec) * 1000.0 if prefill_tok_per_sec > 0 else 0.0
    )
    # 2 * N_params FLOPs per token for dense transformer forward prefill
    wasted_tflops = (2.0 * (model_params_b * 1e9) * wasted_tokens) / 1e12

    ctx_start = max(0, lcp_chars - 30)
    ctx_a = text_a[ctx_start : min(len(text_a), lcp_chars + 45)]
    ctx_b = text_b[ctx_start : min(len(text_b), lcp_chars + 45)]

    culprit, explanation, suggestion = _diagnose_culprit(
        prompts[0], prompts[best_idx], text_a, text_b, lcp_chars
    )

    diff_lines = list(
        difflib.unified_diff(
            text_a.splitlines(),
            text_b.splitlines(),
            fromfile="prompt_a",
            tofile=f"prompt_{chr(ord('a') + best_idx)}" if best_idx < 26 else f"prompt_{best_idx}",
            lineterm="",
            n=2,
        )
    )
    unified_diff = "\n".join(diff_lines) if diff_lines else "(no differences)"

    return XRayReport(
        prompt_count=len(prompts),
        total_chars_a=len(text_a),
        total_chars_b=len(text_b),
        total_tokens_a=len(toks_a),
        total_tokens_b=len(toks_b),
        lcp_chars=lcp_chars,
        lcp_tokens=lcp_tokens,
        shared_prefix_ratio=shared_ratio,
        divergence_byte_offset=div_byte,
        divergence_token_offset=lcp_tokens,
        divergence_context_a=ctx_a,
        divergence_context_b=ctx_b,
        culprit_category=culprit,
        culprit_explanation=explanation,
        fix_suggestion=suggestion,
        wasted_prefill_tokens=wasted_tokens,
        estimated_wasted_ttft_ms=wasted_ttft_ms,
        estimated_wasted_tflops=wasted_tflops,
        unified_diff=unified_diff,
    )


def format_xray_report(report: XRayReport, color: bool = True) -> str:
    """Render an XRayReport as a clean, colorized terminal diagnostic."""
    RST = "\033[0m" if color else ""
    BOLD = "\033[1m" if color else ""
    CYAN = "\033[36m" if color else ""
    GREEN = "\033[32m" if color else ""
    YELLOW = "\033[33m" if color else ""
    RED = "\033[31m" if color else ""
    DIM = "\033[2m" if color else ""

    ratio_pct = report.shared_prefix_ratio * 100.0
    ratio_color = GREEN if ratio_pct >= 80 else (YELLOW if ratio_pct >= 40 else RED)

    lines: List[str] = [
        f"{BOLD}{CYAN}kvscope prefix-xray — Silent KV Prefix-Cache Miss Diagnostic{RST}",
        f"{DIM}{'-' * 72}{RST}",
        f"  Prompts compared   : {report.prompt_count}",
        f"  Shared prefix (LCP): {ratio_color}{BOLD}{ratio_pct:.1f}%{RST} "
        f"({report.lcp_tokens} / {min(report.total_tokens_a, report.total_tokens_b)} tokens, "
        f"{report.lcp_chars} chars)",
        f"  Divergence offset  : {YELLOW}byte {report.divergence_byte_offset}{RST} "
        f"| {YELLOW}token #{report.divergence_token_offset}{RST}",
        f"  Culprit detected   : {RED}{BOLD}{report.culprit_category}{RST}",
        f"  Wasted prefill     : {report.wasted_prefill_tokens} tokens "
        f"(~{report.estimated_wasted_ttft_ms:.1f} ms TTFT, "
        f"~{report.estimated_wasted_tflops:.2f} TFLOPs @ 70B)",
        f"  {DIM}Token counts use a built-in approximate tokenizer; the byte offset is exact.{RST}",
        "",
        f"  {BOLD}Why:{RST} {report.culprit_explanation}",
        f"  {BOLD}Fix:{RST} {GREEN}{report.fix_suggestion}{RST}",
        "",
        f"  {BOLD}Divergence Window:{RST}",
        f"    {RED}- A:{RST} {report.divergence_context_a!r}",
        f"    {GREEN}+ B:{RST} {report.divergence_context_b!r}",
        "",
        f"  {BOLD}Unified Diff:{RST}",
    ]

    for dl in report.unified_diff.splitlines()[:30]:
        if dl.startswith("+") and not dl.startswith("+++"):
            lines.append(f"    {GREEN}{dl}{RST}")
        elif dl.startswith("-") and not dl.startswith("---"):
            lines.append(f"    {RED}{dl}{RST}")
        elif dl.startswith("@@"):
            lines.append(f"    {CYAN}{dl}{RST}")
        else:
            lines.append(f"    {DIM}{dl}{RST}")

    lines.append(f"{DIM}{'-' * 72}{RST}")
    return "\n".join(lines) + "\n"
