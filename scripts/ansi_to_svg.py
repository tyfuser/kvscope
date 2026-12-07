"""Render captured kvscope ANSI output into an animated terminal SVG for the README.

Usage: python scripts/ansi_to_svg.py frames.ansi docs/kvscope.svg [--title TEXT] [--seconds 2.5]

Each dashboard frame (starting with "kvscope <engine> · ") becomes one step of a looping animation.
Only the SGR codes kvscope emits are handled: reset, bold, dim, reverse and four colors.
"""

from __future__ import annotations

import argparse
import html
import re
from typing import List, Tuple

SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")
HEADER_RE = re.compile(r"^kvscope \S+ · ")  # first line of each dashboard frame
COLORS = {"31": "#ff6b6b", "32": "#51cf66", "33": "#fcc419", "36": "#4dabf7"}
FG, DIM_FG, BG = "#d0d7de", "#7d8590", "#0d1117"
CW, LH, PAD, TOP = 8.4, 18.0, 16.0, 40.0  # char width, line height, padding, title bar


def parse_line(line: str) -> List[Tuple[str, str, bool]]:
    """Split one line into (text, color, bold) runs."""
    runs: List[Tuple[str, str, bool]] = []
    color, bold, pos = FG, False, 0
    for m in SGR_RE.finditer(line):
        if m.start() > pos:
            runs.append((line[pos : m.start()], color, bold))
        for code in (m.group(1) or "0").split(";"):
            if code in ("", "0"):
                color, bold = FG, False
            elif code == "1":
                bold = True
            elif code == "2":
                color = DIM_FG
            elif code in COLORS:
                color = COLORS[code]
            elif code == "7":
                color = "REV:" + color
        pos = m.end()
    if pos < len(line):
        runs.append((line[pos:], color, bold))
    return runs


def render_frame(lines: List[str]) -> str:
    out = []
    for row, line in enumerate(lines):
        y = TOP + PAD + (row + 1) * LH - 4
        col = 0
        for text, color, bold in parse_line(line):
            if not text:
                continue
            x = PAD + col * CW
            weight = ' font-weight="700"' if bold else ""
            if color.startswith("REV:"):
                fill = color[4:]
                out.append(
                    f'<rect x="{x:.1f}" y="{y - LH + 5:.1f}" width="{len(text) * CW:.1f}" height="{LH:.1f}" '
                    f'rx="3" fill="{fill}"/>'
                )
                color = BG
            out.append(
                f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}"{weight} textLength="{len(text) * CW:.1f}" '
                f'lengthAdjust="spacingAndGlyphs">{html.escape(text)}</text>'
            )
            col += len(text)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--title", default="kvscope --url http://127.0.0.1:18000")
    ap.add_argument("--seconds", type=float, default=2.5)
    args = ap.parse_args()

    raw = open(args.src, encoding="utf-8").read().replace("\x1b[2J\x1b[H", "")
    frames: List[List[str]] = []
    for line in raw.rstrip("\n").split("\n"):
        if HEADER_RE.match(SGR_RE.sub("", line)) or not frames:
            frames.append([])
        frames[-1].append(line)
    rows = max(len(f) for f in frames)
    cols = max(len(SGR_RE.sub("", ln)) for f in frames for ln in f)
    width, height = PAD * 2 + cols * CW, TOP + PAD * 2 + rows * LH
    n, step = len(frames), args.seconds
    total = n * step

    css = [
        "text{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace;"
        "font-size:14px;white-space:pre}",
        ".f{opacity:0;animation:show %.1fs steps(1,end) infinite}" % total,
        "@keyframes show{0%%{opacity:1}%.4f%%{opacity:0}100%%{opacity:0}}" % (100.0 / n),
    ]
    groups = []
    for i, frame in enumerate(frames):
        groups.append(f'<g class="f" style="animation-delay:{i * step:.1f}s">\n{render_frame(frame)}\n</g>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" \
viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="kvscope dashboard recorded against vLLM">
<style>{"".join(css)}</style>
<rect width="100%" height="100%" rx="10" fill="{BG}"/>
<circle cx="20" cy="20" r="6" fill="#ff5f57"/><circle cx="40" cy="20" r="6" fill="#febc2e"/>\
<circle cx="60" cy="20" r="6" fill="#28c840"/>
<text x="{width / 2:.0f}" y="25" fill="{DIM_FG}" text-anchor="middle">{html.escape(args.title)}</text>
{chr(10).join(groups)}
</svg>
"""
    open(args.dst, "w", encoding="utf-8").write(svg)
    print(f"{n} frames, {cols}x{rows} chars -> {args.dst}")


if __name__ == "__main__":
    main()
