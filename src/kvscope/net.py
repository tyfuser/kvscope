"""HTTP for talking to the server under test: direct, never through a system proxy.

urllib honours HTTP_PROXY / HTTPS_PROXY. On a laptop with a proxy set, requests to a GPU
server would go through it: they fail with a 502 from the proxy, or, worse, succeed with the
proxy's latency added to every TTFT and TPOT kvscope measures. kvscope connects directly
unless KVSCOPE_USE_PROXY=1 is set (for a server reachable only through a proxy).
"""

from __future__ import annotations

import os
import urllib.request

_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def urlopen(req, timeout: float = 10.0):  # type: ignore[no-untyped-def]
    if os.environ.get("KVSCOPE_USE_PROXY", "").strip() not in ("", "0"):
        return urllib.request.urlopen(req, timeout=timeout)  # nosec B310
    return _DIRECT.open(req, timeout=timeout)  # nosec B310
