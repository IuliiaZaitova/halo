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

Idiom meaning accuracy rose from 0.65131 to 0.73682. Generation used one H100, training seed 13, sampling seeds 0, 1 and 2, temperature 0.7, top-p 1 and up to 128 new tokens. Gemma 4 31B scored the archived outputs via OpenRouter.

## How to reproduce

```bash
cd idiom_rl_project && python scripts/restore.py izaitova/halo-idiom-de-en && python scripts/eval.py --model izaitova/Qwen3-4B-Instruct-2507-idiom-grpo --data data/test_unseen.jsonl --seeds 0 1 2 --temperature 0.7 --max-tokens 128
```

A blinded project reviewer marked 64% of base and 70% of full GRPO outputs correct across 50 pairs. The interval includes zero. Local rerun timing and parity are pending.

## What it builds on

Halo, Qwen3, Wiktionary and Tatoeba. Links and attributions appear in the writeup.

## Limits

Mostly synthetic examples. Automatic judgments. General capabilities remain untested.

## Acknowledgment

- Rules read and accepted by: @IuliiaZaitova, 2026-12-13
