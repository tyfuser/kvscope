# Contributing to kvscope

Thanks for helping. kvscope has **no runtime dependencies**, and that is deliberate:
please keep it that way (standard library only, Python 3.9+).

## Set up

```bash
git clone https://github.com/tyfuser/kvscope && cd kvscope
uv venv && uv pip install -e . pytest
```

## Before you open a pull request

```bash
uv run pytest
uvx ruff check src tests
uvx ruff format src tests
```

CI runs the same checks on Python 3.9 through 3.14.

## Adding support for a metric

Engine metrics change between releases, so every metric kvscope reads should be:

1. **Real.** Link the upstream source line (vLLM `vllm/v1/metrics/loggers.py`, SGLang
   `python/sglang/srt/observability/metrics_collector.py`) in your PR description.
2. **Optional.** Show it only when the server exposes it; never fill in an estimate.
3. **Tested.** Add a test with a Prometheus text sample copied from a real `/metrics` page.

If you can, paste kvscope output from a real server, with the engine version, in the PR.

## Reporting a metric mismatch

Open an issue with the engine and version, the command you ran, and the relevant lines of
`curl -s http://<server>/metrics`.

## Regenerating the README recording

`docs/kvscope.svg` is rendered from real output, not drawn by hand. Capture frames from a
loaded server, then render them:

```bash
kvscope --url http://<server>:8000 --steps 5 --interval 3 > frames.ansi
python scripts/ansi_to_svg.py frames.ansi docs/kvscope.svg --title "kvscope --url ..."
```
