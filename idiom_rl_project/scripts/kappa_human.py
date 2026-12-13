#!/usr/bin/env python3
"""Cohen's kappa between the human labels in labels/judge_sheet_50.csv and every judge in data/judge_sanity/.

  python scripts/kappa_human.py [--sheet labels/judge_sheet_50_filled.csv]   # table on stdout and in labels/kappa_human.md

Human labels may use the 4-label scheme or the 3-class one (correct / literal / wrong; correct = figurative or
paraphrase). Kappa is computed on 3 classes (judges' figurative|paraphrase -> correct) and on the binary label.
Also: agreement of the human and of each judge with the synthetic key (synthetic_literal -> literal,
synthetic_wrong -> wrong) on the 20 synthetic rows.

Per judge: n (items both labelled), raw agreement and kappa on the 4 labels, kappa on the binary "meaning kept"
label (figurative|paraphrase vs literal|wrong) with a bootstrap 95% CI. Pre-registered reading (labels/README.md):
binary kappa >= 0.6 -> judge metric can be primary; 0.4-0.6 -> report both, human subset primary; < 0.4 -> not a metric.
"""
import csv
import json
import random
from pathlib import Path

LABELS = ("figurative", "literal", "paraphrase", "wrong")
HUMAN_OK = LABELS + ("correct",)
D = Path("data/judge_sanity")


def kappa(x, y):
    n = len(x)
    if n == 0:
        return float("nan")
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def three(lab):
    return "correct" if lab in ("figurative", "paraphrase", "correct") else lab


def binary(lab):
    return "kept" if three(lab) == "correct" else "lost"


def boot_ci(x, y, n=2000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(x)))
    ks = [k for k in (kappa([x[i] for i in s], [y[i] for i in s]) for s in (rng.choices(idx, k=len(idx)) for _ in range(n))) if k == k]
    ks.sort()
    return (ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]) if ks else (float("nan"), float("nan"))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="labels/judge_sheet_50.csv")
    a = ap.parse_args()
    human = {}
    for r in csv.DictReader(open(a.sheet, encoding="utf-8")):
        lab = r["human_label"].strip().lower()
        if lab:
            if lab not in HUMAN_OK:
                raise SystemExit(f"{r['item_id']}: label {lab!r} is not one of {HUMAN_OK}")
            human[r["item_id"]] = lab
    if not human:
        raise SystemExit(f"{a.sheet} has no human_label yet")
    key = {r["item_id"]: r for r in csv.DictReader(open(D / "sheet_key.csv", encoding="utf-8"))}
    expected = {i: {"synthetic_literal": "literal", "synthetic_wrong": "wrong"}.get(key[i]["kind"]) for i in key}
    syn = [i for i in human if expected.get(i)]
    hv = [three(v) for v in human.values()]
    lines = [f"Human labels ({a.sheet}): {len(human)} of 50 (" + ", ".join(f"{c} {hv.count(c)}" for c in ("correct", "literal", "wrong")) + ")",
             f"Human vs synthetic key (20 synthetic rows): {sum(three(human[i]) == expected[i] for i in syn)}/{len(syn)} agree", "",
             "| judge | n | agree (3) | kappa (3) | kappa (binary) | 95% CI (binary) | judge vs synthetic key |",
             "|---|---|---|---|---|---|---|"]
    for p in sorted(D.glob("judged_*.jsonl")):
        j = {r["uid"]: r["label"] for r in map(json.loads, open(p, encoding="utf-8"))}
        pairs = [(three(h), three(j[key[i]["uid"]])) for i, h in human.items() if j.get(key[i]["uid"])]
        if not pairs:
            continue
        hx, jx = [x for x, _ in pairs], [y for _, y in pairs]
        bh, bj = [binary(x) for x in hx], [binary(y) for y in jx]
        lo, hi = boot_ci(bh, bj)
        sk = [three(j.get(key[i]["uid"]) or "") == expected[i] for i in syn if j.get(key[i]["uid"])]
        lines.append(f"| {p.stem[len('judged_'):]} | {len(pairs)} | {sum(x == y for x, y in pairs) / len(pairs):.2f} | "
                     f"{kappa(hx, jx):.2f} | {kappa(bh, bj):.2f} | [{lo:.2f}, {hi:.2f}] | {sum(sk)}/{len(sk)} |")
    text = "\n".join(lines) + "\n"
    Path("labels/kappa_human.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
