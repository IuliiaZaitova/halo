# Did it get the idiom? Meaning-aware GRPO for German to English translation

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, openrouter
- Team lead: @IuliiaZaitova
- Branch of the public fork that holds the final code: work

## What changed and why

Supervised tuning reduced literal renderings but increased other meaning errors. We added a custom environment to Halo Async GRPO. Its reward combines reference checks with a meaning judge. Removing the judge lost most of the improvement.

## Result

Idiom meaning accuracy rose from 65.95% to 74.40% (+8.449 percentage points). Generation used one H100, training seed 13, sampling seeds 0, 1 and 2, temperature 0.7, top-p 1 and up to 128 new tokens. Local Gemma 4 31B scored all 651 sentences per seed. The literal error rate fell from 22.22% to 6.30%. The [Space](https://huggingface.co/spaces/izaitova/halo-idiom-rl) reports the earlier hosted evaluation (65.13% to 73.68%).

## How to reproduce

```bash
cd idiom_rl_project && python scripts/restore.py izaitova/halo-idiom-de-en && python scripts/eval.py --model izaitova/Qwen3-4B-Instruct-2507-idiom-grpo --data data/test_unseen.jsonl --seeds 0 1 2 --temperature 0.7 --max-tokens 128
```

Restoring the data took 2.52 seconds. Base evaluation took 948.47 seconds and GRPO took 620.72 seconds with the judge already downloaded. For the baseline, substitute `Qwen/Qwen3-4B-Instruct-2507` for the model ID.

A blinded project reviewer marked 64% of base and 70% of full GRPO outputs correct across 50 pairs. The interval includes zero. 

## What it builds on

Halo, Qwen3, Wiktionary and Tatoeba. Links and attributions appear in the writeup.

## Limits

Mostly synthetic examples. Automatic judgments. On 125 diagnostic prompts, strict passes rose from 74 to 78, while instruction following fell from 10/25 to 8/25. Arithmetic exact matches rose from 0/25 to 5/25, but correct final numbers fell from 25/25 to 22/25 in a post hoc check.

## Acknowledgment

- Rules read and accepted by: @IuliiaZaitova, 2026-12-13
