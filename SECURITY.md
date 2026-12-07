# Security policy

kvscope only reads `/metrics` over HTTP(S) and, with `kvscope proxy`, forwards
`/v1/chat/completions` traffic to the upstream you configure. The proxy listens on
`127.0.0.1` by default; do not expose it to untrusted networks.

To report a vulnerability, please use GitHub's private
[security advisory form](https://github.com/tyfuser/kvscope/security/advisories/new)
rather than a public issue.
