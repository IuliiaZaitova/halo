#!/usr/bin/env python3
"""Judge sanity run on dev items. Stages:

  prepare   pick 50 dev items (one per idiom), write ids; (afterwards run scripts/gen_outputs.py on them), then build the
            sanity set: base-model output + reference + synthetic literal + synthetic wrong variants (open-weights
            generator, cost-logged) with expected labels
  run       label the set with one judge backend  --judge api:<model> | local_hf:<model>   -> judged_<tag>.jsonl
  report    accuracy against the expected labels, confusion, inter-judge agreement (Cohen's kappa), cost
  sheet     50-item blind hand-label CSV for the human (labels/judge_sheet_50.csv) + a key file kept out of the sheet

Expected labels are a SANITY check (a synthetic literal translation should be `literal`), not a validation: the human
labels in labels/judge_sheet_50.csv are the validation (labels/README.md).
"""
import argparse
import collections
import csv
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl import llm  # noqa: E402
from idiom_rl.judge import ApiJudge, LABELS, LocalHFJudge  # noqa: E402

D = Path("data/judge_sanity")
VARIANT_PROMPT = """German sentence: {de}
German idiom in it: "{idiom}" (meaning: {meaning})
Reference translation: {ref}
Write two alternative English translations of the whole sentence:
1. "literal": translate the idiom WORD FOR WORD so its figurative meaning is lost (keep everything else fluent).
2. "wrong": a fluent English sentence that keeps the sentence structure but gives the idiom a clearly WRONG figurative
   meaning (not a literal rendering).
Return JSON: {{"literal": "...", "wrong": "..."}}"""


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def stage_prepare(a):
    dev = read("data/dev.jsonl")
    by = collections.defaultdict(list)
    for r in dev:
        by[r["idiom"]].append(r)
    rng = random.Random(a.seed)
    ids = []
    for idiom in sorted(by):
        rows = sorted(by[idiom], key=lambda r: (r["origin"] == "synthetic", r["id"]))
        ids.append(rows[0]["id"] if rng.random() < 0.7 else rng.choice(rows)["id"])
    rng.shuffle(ids)
    ids = ids[: a.n]
    D.mkdir(parents=True, exist_ok=True)
    json.dump(ids, open(D / "ids.json", "w"))
    print("picked", len(ids), "dev items; now run: python scripts/gen_outputs.py --ids data/judge_sanity/ids.json --out data/judge_sanity/base_outputs.jsonl")


def stage_build(a):
    dev = {r["id"]: r for r in read("data/dev.jsonl")}
    hyps = {r["id"]: r["hyp"] for r in read(D / "base_outputs.jsonl")}
    items = []

    def variants(i):
        r = dev[i]
        de = r["prompt"].split("\n", 1)[1]
        text = llm.chat([{"role": "user", "content": VARIANT_PROMPT.format(de=de, idiom=r["idiom"], meaning=r["meaning_en"], ref=r["answer"])}],
                        model=a.model or "deepseek/deepseek-v4.1-flash", purpose="sanity_variants", max_tokens=400)
        return llm.parse_json(text)

    with ThreadPoolExecutor(8) as ex:
        vs = dict(zip(hyps, ex.map(variants, hyps)))
    for i, h in hyps.items():
        r = dev[i]
        base = {"item_id": i, "source": r["source"], "idiom": r["idiom"], "meaning_en": r["meaning_en"], "reference": r["answer"]}
        items.append({**base, "kind": "base_model", "hyp": h, "expected": None})
        items.append({**base, "kind": "reference", "hyp": r["answer"], "expected": "ok"})
        items.append({**base, "kind": "synthetic_literal", "hyp": vs[i].get("literal", ""), "expected": "literal"})
        items.append({**base, "kind": "synthetic_wrong", "hyp": vs[i].get("wrong", ""), "expected": "wrong"})
    items = [x for x in items if x["hyp"]]
    for k, x in enumerate(items):
        x["uid"] = f"s{k:03d}"
    with open(D / "sanity_set.jsonl", "w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(len(items), "items", dict(collections.Counter(x["kind"] for x in items)))


def tag_of(spec):
    return re.sub(r"[^A-Za-z0-9.-]+", "_", spec)


def stage_run(a):
    items = read(D / "sanity_set.jsonl")
    kind, _, model = a.judge.partition(":")
    if kind == "api":
        j = ApiJudge(model, purpose="judge_sanity", reasoning=a.reasoning, max_tokens=a.max_tokens)
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda x: j.label(x["source"], x["idiom"], x["reference"], x["hyp"]), items))
    elif kind == "local_hf":
        j = LocalHFJudge(model)
        res = []
        for n, x in enumerate(items):
            res.append(j.label(x["source"], x["idiom"], x["reference"], x["hyp"]))
            if n % 20 == 0:
                print(n, flush=True)
    else:
        raise SystemExit("--judge api:<model> | local_hf:<model>")
    with open(D / f"judged_{tag_of(a.judge)}.jsonl", "w", encoding="utf-8") as f:
        for x, (lab, why) in zip(items, res):
            f.write(json.dumps({"uid": x["uid"], "label": lab, "reason": why}, ensure_ascii=False) + "\n")
    print(a.judge, "labelled", sum(lab is not None for lab, _ in res), "of", len(res))


def kappa(x, y):
    n = len(x)
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def binary(lab):
    return None if lab is None else ("ok" if lab in ("figurative", "paraphrase") else lab)


def stage_report(a):
    items = {x["uid"]: x for x in read(D / "sanity_set.jsonl")}
    judged = {p.stem[len("judged_"):]: {r["uid"]: r["label"] for r in read(p)} for p in sorted(D.glob("judged_*.jsonl"))}
    lines = ["| judge | coverage | agree w/ expected (ok/literal/wrong) | reference->meaning kept | literal->literal | wrong->wrong | base-model outputs: figurative/paraphrase/literal/wrong |",
             "|---|---|---|---|---|---|---|"]
    for tag, lab in judged.items():
        cov = sum(v is not None for v in lab.values()) / len(lab)
        exp = [(u, binary(lab[u]), items[u]["expected"]) for u in lab if items[u]["expected"] and lab[u]]
        acc = sum(b == e for _, b, e in exp) / max(1, len(exp))
        by_kind = {}
        for k, e in (("reference", "ok"), ("synthetic_literal", "literal"), ("synthetic_wrong", "wrong")):
            sel = [binary(lab[u]) for u in lab if items[u]["kind"] == k and lab[u]]
            by_kind[k] = sum(s == e for s in sel) / max(1, len(sel))
        base = collections.Counter(lab[u] for u in lab if items[u]["kind"] == "base_model" and lab[u])
        lines.append(f"| {tag} | {cov:.2f} | {acc:.2f} | {by_kind['reference']:.2f} | {by_kind['synthetic_literal']:.2f} | "
                     f"{by_kind['synthetic_wrong']:.2f} | {'/'.join(str(base.get(l, 0)) for l in ('figurative', 'paraphrase', 'literal', 'wrong'))} |")
    lines += ["", "Pairwise Cohen's kappa on the binary label (ok / literal / wrong, all items both judged):", ""]
    tags = list(judged)
    for i, t1 in enumerate(tags):
        for t2 in tags[i + 1:]:
            us = [u for u in items if judged[t1].get(u) and judged[t2].get(u)]
            lines.append(f"- {t1} vs {t2}: kappa {kappa([binary(judged[t1][u]) for u in us], [binary(judged[t2][u]) for u in us]):.2f} (n={len(us)})")
    spend = collections.defaultdict(float)
    cl = Path("logs/api_costs.jsonl")
    for r in read(cl):
        spend[r["purpose"]] += r["usd"]
    lines += ["", "Spend by purpose (USD): " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(spend.items())) + f"; total {sum(spend.values()):.4f}"]
    (D / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def stage_sheet(a):
    items = read(D / "sanity_set.jsonl")
    rng = random.Random(a.seed)
    pick = {k: [x for x in items if x["kind"] == k] for k in ("base_model", "synthetic_literal", "synthetic_wrong")}
    chosen = rng.sample(pick["base_model"], min(30, len(pick["base_model"]))) + rng.sample(pick["synthetic_literal"], 10) + rng.sample(pick["synthetic_wrong"], 10)
    rng.shuffle(chosen)
    sug = {}
    for p in D.glob("judged_*claude-haiku*.jsonl"):
        sug = {r["uid"]: r["label"] for r in read(p)}
    Path("labels").mkdir(exist_ok=True)
    with open("labels/judge_sheet_50.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "german_sentence", "idiom", "idiom_meaning", "reference", "candidate", "human_label", "notes"])
        for k, x in enumerate(chosen, 1):
            de = next(r for r in read("data/dev.jsonl") if r["id"] == x["item_id"])["prompt"].split("\n", 1)[1]
            w.writerow([f"L{k:02d}", de, x["idiom"], x["meaning_en"], x["reference"], x["hyp"], "", ""])
    with open(D / "sheet_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "uid", "kind", "judge_suggestion_haiku"])
        for k, x in enumerate(chosen, 1):
            w.writerow([f"L{k:02d}", x["uid"], x["kind"], sug.get(x["uid"], "")])
    print("wrote labels/judge_sheet_50.csv (blank human_label) and the key", D / "sheet_key.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "build", "run", "report", "sheet"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--model", default="")
    ap.add_argument("--judge", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reasoning", default="none")
    ap.add_argument("--max-tokens", type=int, default=120)
    a = ap.parse_args()
    {"prepare": stage_prepare, "build": stage_build, "run": stage_run, "report": stage_report, "sheet": stage_sheet}[a.stage](a)
