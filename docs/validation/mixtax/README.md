# What makes mixed prefill+decode steps slow, and what fixes it

Follow-up to [../frontend](../frontend/README.md), which measured the slowdown (Qwen2.5-1.5B, RTX
PRO 5000: 24.6 → 87 ms per step at batch 512) and guessed its cause. Written 2026-12-23, before any
run here.

**Cause, from the source.** Both hosts run FlashAttention 2 (vLLM picks 3 only on Hopper and 4 only
on compute capability 10.x). In FA2's `mha_varlen_fwd` (`csrc/flash_attn/flash_api.cpp`), a call where
every row has one query token (`max_seqlen_q == 1`) folds the query heads that share a KV head into one
pass over the KV cache. One longer row turns that off for the whole call, so every decode row reads
its KV once per query head: 6 times for Qwen2.5-1.5B (12/2 heads), 7 for Qwen2.5-7B (28/4), 4 for
Llama-3-8B (32/8).

**Prior work.** vLLM PR [#58013](https://github.com/vllm-project/vllm/pull/58013) (opened 2026-09-21,
approved, not merged) names the same cause and splits the batch into a decode call and a prefill call.
Its serving tests are 8B models on an A800 at up to 6 req/s, plus one RTX 3090 run. [split.diff](split.diff)
is that PR; it applies to vLLM 0.32 unchanged. We add `reorder_batch_threshold = 1`, because 0.32
does not sort decodes first for this backend.

**Predictions, fixed now:**
- **M1.** Kernel alone, Qwen2.5-1.5B shape, batch 512, context 730: the extra time of the mixed call,
  times 28 layers, is within 35% of the 53 ms seen in serving (PRO 5000).
- **M2.** With as many KV heads as query heads, the mixed call costs at most 1.25x the split one.
- **M3.** Splitting removes at least 80% of the extra kernel time at batch 512.
- **S1.** Serving, batch 512, 62-token prompts at 100/s: the split cuts the extra time per mixed step
  by at least 60%, on both GPUs.
- **S2.** FlashInfer, which has separate decode and prefill kernels, does the same.
- **S3.** At a rate where the stock server collapses, the split server keeps median TPOT under half
  the stock one's.

**What it decides.** If S2 holds, the problem is a backend choice plus a known patch, not a research
direction by itself.

Scripts: [micro.py](micro.py) (kernel), [serve.py](serve.py) (server), [run.sh](run.sh) (one host).

## Amendment, 2026-12-23 ~11:55 +0800

Written with the kernel test and the stock server's rows seen, and no split or FlashInfer serving row.

**Rates.** The stock server did not collapse at the planned rates, so S3 has nothing to test there.
[run2.sh](run2.sh) repeats all three arms at 28 and 34 req/s (PRO 5000) and 17 and 21 (5880).

**A published claim this may explain.** "Threshold-Based Exclusive Batching for LLM Inference" (ICML 2026,
[arXiv 2606.00516](https://arxiv.org/abs/2606.00516)) measures when a mixed batch's attention costs more
than a pure-decode batch of the same token count: from about 20% decode tokens on an RTX PRO 6000,
from about 80% on an H200. It puts the gap down to memory bandwidth. The authors'
[repository](https://github.com/weifang231/eb-vllm) says vLLM uses FA2 on the former, and FA3 on
Hopper, so bandwidth and kernel version change together. [crossover.py](crossover.py) keeps the GPU
fixed and changes only the call: Qwen3-4B attention shape (32/8 heads), 4096 tokens, one prompt plus
single-token decode rows.
- **X1.** One mixed call (stock) crosses pure decode at a decode share of 30% or less, on both GPUs.
- **X2.** The same batch split in two calls does not cross below 70%.

If both hold, a low crossover on these GPUs comes from the kernel call, not from their bandwidth. That is a
kernel-level test on other GPUs than the paper's, not a rerun of its serving results.

## Results, 2026-12-23

Scored with [score.py](score.py) ([score.json](score.json)); raw rows in [pro5000](pro5000) and [5880](5880).

| | PRO 5000 | 5880 | |
|---|---|---|---|
| M1 extra kernel time, 28 layers, batch 512 | 43.5 ms (53 seen earlier in serving) | 56.2 ms | holds |
| M2 mixed / split with equal heads | 0.98 | 0.98 | holds |
| M3 removed by splitting | 99% | 99% | holds |
| S1 extra per mixed step, stock → split | 60.4 → 3.5 ms (−94%) | 82.5 → 6.1 ms (−93%) | holds |
| S2 stock → FlashInfer | 60.4 → 3.3 ms (−95%) | 82.5 → 5.6 ms (−93%) | holds |
| S3 split TPOT under half of stock's | 28/s: 10.4 vs 33.3; 34/s: 14.3 vs 30.9 | 17/s: 10.1 vs 23.5; **21/s: 14.2 vs 20.0** | fails at 1 of 4 |
| X1 one call crosses at ≤30% decode | between 20 and 30% (context 512) | between 20 and 30% | holds |
| X2 split never crosses below 70% | context 512: never | never | holds at 512, not at 16 |

- **Mean step time with prompts arriving, batch 512:** PRO 5000 83.4 ms stock, 26.4 split, 26.1 FlashInfer
  (pure decode 23). 5880: 120.1, 44.2, 41.0 (pure decode 38).
- **At 34 req/s on the PRO 5000** the stock server has 1024 running and moves 11.9k tok/s (prompt and
  output); split has 369 and 25.9k, FlashInfer 351 and 25.7k. One 20 s window each.
- **S3's miss.** TPOT counts finished requests only, and a collapsed server mostly finishes short ones, so
  it flatters stock. The engine's step at 21/s is 72.8 vs 22.0 ms. The criterion still failed.
- **X1 and X2 at context 16.** One call is dearer than pure decode at every share, up to 13.5x. The split
  is dearer at 0-20% too, by up to 1.36x, because a prompt token costs more than a decode token with
  almost no context. X2 as written fails there.

**Corrections.** split.diff does not run on 0.32 unchanged, as said above: it names `fa_versions`, which
0.32 calls `fa_version`. The first split and FlashInfer servers died at start-up for this and for a missing
libcudart at link time; [run2.sh](run2.sh) fixes both and reruns them. No torch profile was taken; removing
the cause in the live server is the evidence instead.

**What it means.**
- The slowdown is one FA2 dispatch rule. PR #58013 has the fix; until it lands,
  `--attention-backend FLASHINFER` avoids it on these GPUs. So the slowdown is not a research
  direction by itself, as decided above.
- On a fixed GPU, the low crossover of arXiv 2606.00516 appears with the one-call kernel and goes away
  with two calls. That is evidence about the kernel, on other GPUs and with one prompt per batch. Whether
  exclusive batching still beats mixed batching in serving once the kernel is fixed is not tested here.
