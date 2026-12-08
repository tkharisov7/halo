# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @tkharisov7
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo launches one AdamWBF16 update kernel per eligible tensor on Hopper. This change allows up to 256 compatible tensors to share each launch, using the existing Blackwell code path. The hypothesis is that reducing launch and transfer overhead helps most at smaller token batches.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

White Circle's [multi-tensor AdamWBF16 implementation](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/halo/optimizers/adamw_bf16.py).

## Limits

Hopper numerical equivalence and end-to-end Qwen3-4B measurements are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @tkharisov7, 2026-12-08
