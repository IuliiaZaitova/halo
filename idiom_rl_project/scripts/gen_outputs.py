#!/usr/bin/env python3
"""Generate translations for a jsonl of rows with a local HF model (CPU ok, batched, greedy). Used for the judge
sanity run; on a GPU box scripts/eval.py (vLLM) is the real generator.

  python scripts/gen_outputs.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/dev.jsonl --n 40 --out data/judge_sanity/base_outputs.jsonl
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl.env_prompt import SYSTEM_PROMPT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data/dev.jsonl")
    ap.add_argument("--ids", default="", help="json list of ids to use instead of a random sample")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in open(a.data, encoding="utf-8")]
    if a.ids:
        want = set(json.load(open(a.ids)))
        rows = [r for r in rows if r["id"] in want]
    else:
        rows = random.Random(a.seed).sample(rows, min(a.n, len(rows)))
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).eval()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(rows), a.batch):
            chunk = rows[i:i + a.batch]
            texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"]}],
                                             add_generation_prompt=True, tokenize=False) for r in chunk]
            enc = tok(texts, return_tensors="pt", padding=True)
            with torch.no_grad():
                out = lm.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False)
            for r, o in zip(chunk, out):
                hyp = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({"id": r["id"], "model": a.model, "hyp": hyp}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i + len(chunk)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
