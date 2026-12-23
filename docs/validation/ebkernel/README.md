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

## Results, 2026-12-23

Scored with [score.py](score.py) ([score.json](score.json)). Total tokens/s; MB is the mean of its two runs.

| GPU, model | MB stock | MB split | Best EB (theta) | EB edge, stock | EB edge, split |
|---|---|---|---|---|---|
| RTX PRO 5000, Llama-3-8B | 6087 | 9627 | 9481 (0.1) | **+55.8%** | **−1.5%** |
| RTX PRO 5000, Qwen2.5-7B | 6757 | 11650 | 11793 (0.25) | +74.5% | +1.2% |
| RTX 5880, Llama-3-8B | 3790 | 4688 | 4761 (0.1) | +25.7% | +1.6% |
| RTX 5880, Qwen2.5-7B | 4028 | 5789 | 5761 (0.25) | +43.0% | −0.5% |

- **R1, R2, R3 and R4 all hold.** R4: EB differs by 0.1-1.4% between kernels, so the split changes only mixed
  steps. EB ran no mixed step and no cell preempted.
- **Noise:** the two MB runs differ by 0.1-1.7%. EB's two 40 s windows differ by up to 9%, since one EB cycle is
  long, so split edges of −1.5 to +1.6% are no difference.
- **What EB still does.** At theta 0.5 it trades TTFT for TPOT: 126 vs 160 ms per token and 54 vs 44 s to first
  token on the PRO 5000 with Llama-3-8B. That is a latency choice, not a throughput gain.

**What it means.** On these two GPUs, exclusive batching's throughput gain over vLLM's mixed batching comes from
FA2's one-call path. At the same bandwidth, fixing the call removes it. The paper's own low-bandwidth results may have the same
cause, since its GPUs there also run FA2, but this does not show it: other GPUs, other models, a fixed theta
instead of its controller, and one length mix.

**Prior work check.** No paper, issue or PR found that makes this point about arXiv 2606.00516. vLLM issue
[#64058](https://github.com/vllm-project/vllm/issues/64058) reports a related loss on FA3: long decodes
lose split-KV when a prefill chunk shares the batch.

**Next, by the rule above:** one H100, where bandwidth is high and FA3 is the default. Forcing FA2 there tests the
other half: if EB starts to win, the kernel is enough to make the effect without low bandwidth.

## Follow-up: the paper's Gemma exception, written before running

arXiv 2606.00516 (A.2) finds no crossover on Gemma-3-1B-IT and reads it as support for bandwidth: the model is too
light to fill the memory bus. The kernel gives another reason. FA2 groups query heads only when the layer has no
sliding window (`window_size_left < 0`), and 22 of Gemma-3-1B's 26 layers have one, so there pure decode never gets
the grouping and a mixed batch has nothing to lose.

[gemma.py](gemma.py) times Gemma-3-1B's attention with FA2, with the window and without. The model's size is the
same in both. Predictions, on both GPUs and at contexts 512 and 2048:
- **G1.** With the window, one call on a mixed batch never costs over 1.1x pure decode of the same token count.
- **G2.** Without it, one call costs over 1.1x pure decode at some decode share.

The bandwidth reading predicts no crossover in either.

**Result, 2026-12-23: G1 and G2 hold on both GPUs.** Attention time of one call over pure decode, same tokens:

| Layer | Context | Worst ratio, PRO 5000 / 5880 |
|---|---|---|
| with the window | 512 and 2048 | 0.90 / 0.90 |
| without it | 512 | 3.53 / 3.50 |
| without it | 2048 | 3.61 / 3.65 |

So a light model does show the effect once its window is off, and "too light to fill the bus" is not needed to
explain the exception. One gap: weighted over 22 window and 4 full layers, attention is 1.02x pure decode at a 90%
decode share for context 512, but crosses at about 70% for context 2048 (1.32x at 90%). The paper reports no
crossover for Gemma; I did not find the context it used for that model.
