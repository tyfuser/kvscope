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
# Unix epoch seconds or milliseconds from 2020 to 2040, optionally fractional.
_EPOCH_RE = re.compile(r"\b(?:1[6-9]|2[0-1])\d{8}(?:\d{3})?(?:\.\d+)?\b")
_TIME_LABEL_RE = re.compile(r"\b(?:current\s+time|timestamp|utc|gmt|now|date)\b", re.IGNORECASE)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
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
    tokenizer: str = "approximate"
    block_size: int = 16
    model_params_b: float = 70.0

    @property
    def reusable_blocks(self) -> int:
        """Full KV blocks before the divergence point: what a block-based prefix cache can reuse."""
        return self.lcp_tokens // self.block_size if self.block_size > 0 else 0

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
            "tokenizer": self.tokenizer,
            "block_size": self.block_size,
            "reusable_blocks": self.reusable_blocks,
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


def _has_reordered_tools_or_keys(raw_a: Union[str, Dict[str, Any]], raw_b: Union[str, Dict[str, Any]]) -> bool:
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

    def _has_clock(w: str) -> bool:
        return bool(_ISO_TS_RE.search(w) or _EPOCH_RE.search(w))

    # A clock value on either side (one prompt may have it and the other not), or a time label on both.
    if _has_clock(win_a) or _has_clock(win_b) or (_TIME_LABEL_RE.search(win_a) and _TIME_LABEL_RE.search(win_b)):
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

    if (_UUID_RE.search(win_a) and _UUID_RE.search(win_b)) or (_REQ_ID_RE.search(win_a) and _REQ_ID_RE.search(win_b)):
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
            ("Normalize prompt templates (strip trailing spaces, standardize LF newlines) prior to tokenization."),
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
        (f"Prompts diverge at character {lcp_chars}, invalidating the remaining uncached suffix tokens."),
        (
            "Place static instructions, tool schemas, and shared RAG context at the very start "
            "of the prompt, and append dynamic per-request fields at the end."
        ),
    )


def analyze_prompts(
    prompts: Sequence[Union[str, Dict[str, Any]]],
    model_params_b: float = 70.0,
    prefill_tok_per_sec: float = 4000.0,
    tokenizer: Optional["ServerTokenizer"] = None,
    block_size: int = 16,
) -> XRayReport:
    """Analyze 2+ prompts (strings or OpenAI chat JSON dicts) for silent KV prefix misses.

    With a `tokenizer` (the server's own /tokenize, chat template included) token counts and
    offsets are exact; otherwise a built-in approximate tokenizer is used.
    """
    if len(prompts) < 2:
        raise ValueError("prefix-xray requires at least 2 prompts to compare.")

    serialized = [serialize_prompt(p) for p in prompts]
    if tokenizer is not None:
        tokenized: List[Sequence[Any]] = [tokenizer.tokenize(p) for p in prompts]
    else:
        tokenized = [tokenize_approx(s) for s in serialized]

    # Compare prompt 0 against the earliest-diverging peer.
    if tokenizer is not None:
        best_idx = min(range(1, len(prompts)), key=lambda i: _lcp_tokens(tokenized[0], tokenized[i]))
    else:
        best_idx = min(range(1, len(prompts)), key=lambda i: _lcp_str(serialized[0], serialized[i]))

    toks_a = tokenized[0]
    toks_b = tokenized[best_idx]
    text_a = serialized[0]
    text_b = serialized[best_idx]
    if tokenizer is not None:
        # Show the prompt exactly as the model sees it, chat template included.
        try:
            text_a = tokenizer.detokenize(list(toks_a))
            text_b = tokenizer.detokenize(list(toks_b))
        except ConnectionError:
            pass

    lcp_chars = _lcp_str(text_a, text_b)
    lcp_tokens = _lcp_tokens(toks_a, toks_b)
    div_byte = len(text_a[:lcp_chars].encode("utf-8"))

    denom_toks = max(1, min(len(toks_a), len(toks_b)))
    shared_ratio = lcp_tokens / denom_toks

    wasted_tokens = max(0, len(toks_b) - lcp_tokens)
    wasted_ttft_ms = (wasted_tokens / prefill_tok_per_sec) * 1000.0 if prefill_tok_per_sec > 0 else 0.0
    # 2 * N_params FLOPs per token for dense transformer forward prefill
    wasted_tflops = (2.0 * (model_params_b * 1e9) * wasted_tokens) / 1e12

    ctx_start = max(0, lcp_chars - 30)
    ctx_a = text_a[ctx_start : min(len(text_a), lcp_chars + 45)]
    ctx_b = text_b[ctx_start : min(len(text_b), lcp_chars + 45)]

    culprit, explanation, suggestion = _diagnose_culprit(prompts[0], prompts[best_idx], text_a, text_b, lcp_chars)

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
        tokenizer=tokenizer.name if tokenizer is not None else "approximate",
        block_size=block_size,
        model_params_b=model_params_b,
    )


class ServerTokenizer:
    """Tokenize with a running vLLM or SGLang server (`POST /tokenize`), chat template included."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base = base_url.rstrip("/")
        if self.base.endswith("/metrics"):
            self.base = self.base[: -len("/metrics")]
        if "://" not in self.base:
            self.base = "http://" + self.base
        self.timeout = timeout
        models = self._call("GET", "/v1/models", None)
        data = models.get("data") or []
        if not data:
            raise ConnectionError(f"{self.base}/v1/models lists no model.")
        self.model = str(data[0].get("id"))
        self.chat_template = True  # set to False if /tokenize rejects chat messages
        self.name = f"server ({self.model})"

    def _call(self, method: str, path: str, body: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        import urllib.error
        import urllib.request

        from kvscope import net as _net

        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with _net.urlopen(req, timeout=self.timeout) as resp:  # nosec B310
                return json.loads(resp.read().decode("utf-8"))  # type: ignore[no-any-return]
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ConnectionError(f"{self.base}{path} returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ConnectionError(f"Could not reach {self.base}{path}: {getattr(exc, 'reason', exc)}") from exc

    def tokenize(self, item: Union[str, Dict[str, Any]]) -> List[int]:
        parsed = _try_parse_json(item)
        body: Dict[str, Any] = {"model": self.model}
        if self.chat_template and parsed is not None and isinstance(parsed.get("messages"), list):
            body["messages"] = parsed["messages"]
            if parsed.get("tools"):
                body["tools"] = parsed["tools"]
            body["add_generation_prompt"] = True
            try:
                return self._tokens(self._call("POST", "/tokenize", body))
            except ConnectionError as exc:
                if "HTTP 400" not in str(exc) and "HTTP 422" not in str(exc):
                    raise
                # Older servers (e.g. SGLang 0.5.x) only tokenize plain prompts.
                self.chat_template = False
                self.name = f"server ({self.model}, no chat template)"
            body = {"model": self.model}
        body["prompt"] = serialize_prompt(item) if parsed is not None else str(item)
        return self._tokens(self._call("POST", "/tokenize", body))

    def _tokens(self, resp: Dict[str, Any]) -> List[int]:
        tokens = resp.get("tokens")
        if not isinstance(tokens, list):
            raise ConnectionError(f"{self.base}/tokenize returned no token list.")
        return [int(t) for t in tokens]

    def detokenize(self, tokens: List[int]) -> str:
        resp = self._call("POST", "/detokenize", {"model": self.model, "tokens": tokens, "skip_special_tokens": False})
        text = resp.get("prompt", resp.get("text"))  # vLLM: "prompt", SGLang: "text"
        if not isinstance(text, str):
            raise ConnectionError(f"{self.base}/detokenize returned no text.")
        return text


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
        f"  Reusable from cache: {report.reusable_blocks} full blocks of {report.block_size} tokens "
        f"({report.reusable_blocks * report.block_size} tokens)",
        f"  Recomputed prefill : {report.wasted_prefill_tokens} tokens per request "
        f"(~{report.estimated_wasted_ttft_ms:.1f} ms TTFT, "
        f"~{report.estimated_wasted_tflops:.2f} TFLOPs @ {report.model_params_b:g}B, estimated)",
        (
            f"  {DIM}Tokens: exact, from {report.tokenizer} with its chat template.{RST}"
            if report.tokenizer.startswith("server") and "no chat template" not in report.tokenizer
            else f"  {DIM}Tokens: from {report.tokenizer}; its /tokenize does not accept chat messages, so the template "
            f"is approximated.{RST}"
            if report.tokenizer.startswith("server")
            else f"  {DIM}Tokens: approximate (pass --url to use your server's tokenizer); the byte offset is exact.{RST}"
        ),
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
