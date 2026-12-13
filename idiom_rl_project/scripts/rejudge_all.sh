#!/bin/bash
# usage: rejudge_all.sh <run> ; judges every downloaded test dir of <run> with gemma and gpt-oss-120b
cd "$(dirname "$0")/.."
for ds in test_unseen test_seen; do
  d=eval_runs/test/T_$1_$ds
  [ -d "$d" ] || continue
  python scripts/rejudge.py $d --data data/$ds.jsonl --judge google/gemma-4-31b-it --key gemma
  python scripts/rejudge.py $d --data data/$ds.jsonl --judge openai/gpt-oss-120b --key gptoss --reasoning low --max-tokens 1500
done
