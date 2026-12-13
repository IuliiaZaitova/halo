"""Re-judge saved eval generations with another judge (paired: same hypotheses, different judge).

  python scripts/rejudge.py eval_runs/T_grpo1_test_unseen --data data/test_unseen.jsonl --judge google/gemma-4-31b-it --key gemma
Reads <dir>/*.seed<N>.jsonl written by scripts/eval.py (source, reference, hyp, ...), looks the idiom up in --data, labels each
(source, hyp) with the judge through OpenRouter and writes <dir>/rejudge_<key>.seed<N>.json = list of labels (None = judge failed).
Identical (source, reference, hyp) triples are judged once (disk cache per judge). Spend goes to COST_LOG with a LLM_BUDGET_USD stop.
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl.judge import ApiJudge  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--data", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    idiom = {}
    for line in open(a.data, encoding="utf-8"):
        r = json.loads(line)
        idiom[r["source"].strip()] = r.get("idiom", "")
    judge = ApiJudge(a.judge, base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"],
                     purpose=f"rejudge_{a.key}", reasoning=a.reasoning, max_tokens=a.max_tokens)
    cache_f = Path("eval_runs/judge_cache") / f"{a.key}.jsonl"
    cache_f.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cache_f.exists():
        for line in open(cache_f, encoding="utf-8"):
            d = json.loads(line)
            cache[d["k"]] = d["l"]
    key = lambda it: json.dumps([it["source"], it["reference"], it["hyp"]], ensure_ascii=False)  # noqa: E731
    files = sorted(glob.glob(f"{a.dir}/*.seed*.jsonl"))
    files = [f for f in files if "rejudge_" not in f]
    items = {f: [json.loads(l) for l in open(f, encoding="utf-8")] for f in files}
    todo = {key(it): it for its in items.values() for it in its if key(it) not in cache}
    print(f"{a.dir}: {sum(map(len, items.values()))} items, {len(todo)} new unique to judge with {a.judge}", flush=True)
    def run(k):
        it = todo[k]
        lab, _ = judge.label(it["source"], idiom.get(it["source"].strip(), ""), it["reference"], it["hyp"])
        return k, lab
    for attempt in range(4):      # transient API failures are not cached: retry the leftovers
        left = [k for k in todo if k not in cache]
        if not left:
            break
        if attempt:
            print(f"  retry {attempt}: {len(left)} unlabeled", flush=True)
        with cf.ThreadPoolExecutor(a.workers) as ex, open(cache_f, "a", encoding="utf-8") as cf_out:
            for k, lab in ex.map(run, left):
                if lab is not None:
                    cache[k] = lab
                    cf_out.write(json.dumps({"k": k, "l": lab}, ensure_ascii=False) + "\n")
                    cf_out.flush()
    for f, its in items.items():
        seed = re.search(r"\.seed(\d+)\.jsonl$", f).group(1)
        labs = [cache.get(key(it)) for it in its]
        Path(f"{a.dir}/rejudge_{a.key}.seed{seed}.json").write_text(json.dumps(labs))
        print(f"  seed{seed}: coverage {sum(l is not None for l in labs) / len(labs):.3f}")


if __name__ == "__main__":
    main()
