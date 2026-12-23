# Which published results could the mixed-batch kernel defect touch?

Survey of 2026-12-23. 128 arXiv titles from four abstract queries, plus web search; 44 full texts fetched and searched for GPU,
model, engine version and attention kernel; the setup passages read for those that matched. Not exhaustive.

## When a result is exposed

All four must hold.
1. **vLLM's V1 engine.** V0 called attention once for prefill and once for decode, so it was safe. V1 makes one call.
   V1 became the default in v0.8.0; in v0.7.x it was opt-in.
2. **FlashAttention 2**: every NVIDIA GPU except Hopper in the versions checked (A100, A800, L20, L40S, RTX).
3. **More query heads than KV heads, and no sliding window.** FA2's grouping needs both.
4. **The claim compares against mixed batches,** or explains why they are slow.

## Papers

| Paper | Setup | Exposed? |
|---|---|---|
| Exclusive batching, [2606.00516](https://arxiv.org/abs/2606.00516) (ICML 2026) | RTX PRO 6000, L40S; Qwen3 (4x, 8x) | **Yes, its central claim.** Our tests in README.md |
| Nexus, [2507.06608](https://arxiv.org/abs/2507.06608) | L20; Qwen2.5-3B (8x), Llama-3.1-8B; vLLM V1 0.8.1 | **Baseline, yes.** It beats vLLM's TBT by 1.24-1.48x. Its "8-10x slowdown" of mixed batches is mostly real prefill work, which it says itself |
| DLFP, [2609.38386](https://arxiv.org/abs/2609.38386) | A100, FA2 stated; vLLM 0.17.1; Qwen3-0.6B (2x) | Baseline, slightly: only 2x heads |
| P-PAS, [2608.15171](https://arxiv.org/abs/2608.15171) | RTX 5090, A100; Qwen2.5-3B (8x) | Baseline, probably; vLLM version not found. Few decodes per step, so likely small |
| Disaggregation revisited, [2601.08833](https://arxiv.org/abs/2601.08833) | A100; Llama-3.2-3B (3x); vLLM V1 | Baseline, yes, but it already finds colocation competitive, so the fix would strengthen it |
| TaiChi, [2508.01989](https://arxiv.org/abs/2508.01989); Tropical, [2606.16264](https://arxiv.org/abs/2606.16264) | A100; vLLM version not found | Unknown |
| DynaServe, [2504.09285](https://arxiv.org/abs/2504.09285) | A100; vLLM 0.7.2 | Not by default (V0) |
| semi-PD, [2504.19867](https://arxiv.org/abs/2504.19867) | vLLM 0.6.0 | No (V0) |
| Kairos, [2607.02043](https://arxiv.org/abs/2607.02043) | A100; DeepSeek-V2-Lite | No: MLA, no KV-head sharing |
| DuetServe [2511.04791](https://arxiv.org/abs/2511.04791), SiblingAttention [2612.05716](https://arxiv.org/abs/2612.05716) | Hopper, FA3 | Not this defect |

**Count: one paper whose main claim is exposed, and a handful whose baseline may be too slow.** This is not a field-wide error.

## Who already knows what

- **The mechanism is known, and in several kernels.** All found or fixed separately, September to December 2026:
  FA2 ([vLLM #58013](https://github.com/vllm-project/vllm/pull/58013), open),
  FA3 ([vLLM #64058](https://github.com/vllm-project/vllm/issues/64058), open),
  FA4 ([flash-attention #3146](https://github.com/Dao-AILab/flash-attention/issues/3146), closed; worked around in
  [torchtitan #5941](https://github.com/pytorch/torchtitan/pull/5941) for RL),
  ROCm ([vLLM #68723](https://github.com/vllm-project/vllm/pull/68723), open),
  Metal ([vllm-metal #1157](https://github.com/vllm-project/vllm-metal/issues/1157)).
- **In papers:** LiquidCP ([2611.04401](https://arxiv.org/abs/2611.04401)) states FA3's version: the batch's longest query
  leaves long-history decodes unsplit.
- **The exclusive-batching paper half says it:** its results suggest FlashAttention kernels "are not fully optimized for
  mixed-batch inference on bandwidth-limited GPUs". It still names bandwidth as the cause.
- **Not found:** anyone showing that a published scheduling gain disappears when the kernel is fixed.

## The pattern under all of these

One call picks one configuration for the whole batch, from the longest row. So a merged batch can cost more than its
parts run apart. That gives a check needing no reference speed: **time(A+B) should not exceed time(A) + time(B).**

Closest work found: AMOEBA ([2105.10016](https://arxiv.org/abs/2105.10016)) finds database performance bugs by timing
equivalent queries; FreeFuzz ([2201.06589](https://arxiv.org/abs/2201.06589)) uses metamorphic relations for performance bugs in
deep-learning libraries; GRIEF ([2605.11202](https://arxiv.org/abs/2605.11202)) fuzzes serving engines, including
interference between requests. None found applies a split-versus-merged check to batches in an inference engine; three
searches only.
