# Does exclusive batching still win once the attention kernel is fixed?

Written 2026-12-23, before any cell below. Follows [../mixtax](../mixtax/README.md).

**The claim tested.** "Threshold-Based Exclusive Batching for LLM Inference" (ICML 2026,
[arXiv 2606.00516](https://arxiv.org/abs/2606.00516)): on GPUs with little memory bandwidth, running
prefill and decode in separate steps (exclusive batching, EB) beats vLLM's mixed batching (MB), by up to
41.9% on an L40S, because the two compete for bandwidth. Its low-bandwidth GPUs run FlashAttention 2 in
vLLM, whose one-call path makes every decode row in a mixed step slower (../mixtax).

**Test.** Same GPU, same bandwidth, two schedulers by two kernels.
- Scheduler: MB is vLLM 0.32's own. EB is [eb_sched.py](eb_sched.py), with the authors' switch rule, a fixed
  threshold theta of 0.1, 0.25 or 0.5, and no adaptive control. The best theta counts, which favours EB.
- Kernel: stock FA2, or FA2 with mixed batches split in two calls (vLLM PR #58013).
- Load, as in the paper's Table 4 setup: random prompts of 256-768 tokens and outputs of 128-384, uniform,
  closed loop, always 2N requests in the system, N = `--max-num-seqs`. No prefix cache. 8192 tokens per step
  (theirs 14336).
- Models: Llama-3-8B (32/8 heads, as Qwen3-8B; N 512 on the RTX PRO 5000, 256 on the RTX 5880), and
  Qwen2.5-7B (28/4 heads; N 1024 and 512). N keeps the KV cache from filling.
- Each cell: 60 s of warm-up, then two 40 s windows; prompt plus output tokens per second from the server's
  counters. Both MB cells run twice, at the start and end.

**Predictions, fixed now.** Edge = best EB / mean MB − 1, on total tokens/s.
- **R1, the effect is there.** Stock kernel, Llama-3-8B: edge at least 10% on both GPUs.
- **R2, the kernel makes it.** With the split, the edge is at most a third of the stock edge, for each GPU
  and model where the stock edge is at least 10%.
- **R3.** With the split, the edge is at most 3% in all four.
- **R4, control.** EB at theta 0.25 gives the same throughput with either kernel, within 3%.

**What it decides.**
- R1 and R2 hold: worth one rented H100, to force FA2 there and see whether EB starts to win.
- The split edge is still 10% or more on Llama-3-8B on both GPUs: the paper's claim stands without the kernel, and this
  direction is dropped.
- Anything between: reported as partial, and decided with the numbers.

**Limits.** Not the paper's GPUs, models or adaptive controller. A 5880 vGPU stands in for the L40S (same AD102 chip).

Seen before writing: one 28 s smoke test of the scripts with Qwen2.5-1.5B on each host (EB split on one,
MB stock on the other), not comparable with each other.
