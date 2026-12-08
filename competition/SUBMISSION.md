# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other (offline GRPO step time)
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal
- Team lead: @tkharisov7
- Branch of the public fork that holds the final code: work

## What changed and why

Halo launches one AdamWBF16 update kernel per eligible tensor on Hopper. This change allows up to 256 compatible tensors to share each launch, using the existing Blackwell code path. The hypothesis is that reducing launch and transfer overhead helps most at smaller token batches.

## Result

Qwen3-4B offline GRPO throughput rose from **6.92 to 7.37 samples/s per GPU** under the reference kit’s geometric-mean score, a **6.50% gain**. Each point used one H200, a maximum completion length of 6,144, seed 42 and three interleaved repeats per commit. Both points passed the data and loss checks.

| Batch size | Baseline samples/s | Grouped samples/s |
| ---: | ---: | ---: |
| 1 | 4.21 | 4.77 |
| 8 | 11.4 | 11.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x1
```

Allow three minutes per invocation in the Halo Hopper image on one H200. The command ran on clean base and modified checkouts with matching batch digests. The reference kit uses the pinned UltraFeedback completion groups.

[Public write-up](https://huggingface.co/spaces/tkharisov7/halo-hopper-adamw)

## What it builds on

White Circle's [multi-tensor AdamWBF16 implementation](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/halo/optimizers/adamw_bf16.py).

## Limits

The gain exceeded measurement noise at batch size 1. At batch size 8 the change was within noise. Measurements cover one model size on H200. The broader CPU conventions suite reproduced the same failures on the original and modified commits.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tkharisov7, 2026-12-08
