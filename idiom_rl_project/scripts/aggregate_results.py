"""Confirmatory test results: tables, paired bootstrap CIs and the results figure.

Reads eval_runs/test/T_<run>_<dataset>/*.seed<N>.jsonl (deepseek label inside) and rejudge_<key>.seed<N>.json (other judges).
Groups: base, sft1, grpo (3 training seeds: grpo1, grpo1_s14, grpo1_s15), abl (reference-only reward, 3 seeds).
Unit of variation: for grpo/abl the training seed (mean of the 3 generation seeds per run); for base/sft1 the generation seed.
CI on grpo - sft1: paired bootstrap over test items, and over idioms (cluster; the more conservative one).
"""
import argparse
import glob
import json
import random
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = {"base": ["base"], "sft1": ["sft1"], "grpo": ["grpo1", "grpo1_s14", "grpo1_s15"], "abl": ["abl_ref", "abl_ref_s14", "abl_ref_s15"]}
PRETTY = {"base": "base", "sft1": "SFT", "grpo": "SFT+GRPO (judge)", "abl": "SFT+GRPO (rule only)"}
JUDGES = {"deepseek": "deepseek-v4.1-flash (train judge)", "gemma": "gemma-4-31b-it", "gptoss": "gpt-oss-120b (keyless fallback)"}
HUMAN = {"tatoeba", "wiktionary"}
IMA = {"figurative", "paraphrase"}


def load(root, run, ds, judge, rows):
    """-> list over gen seeds of per-item labels (None if unavailable)."""
    d = Path(root) / f"T_{run}_{ds}"
    out = []
    for f in sorted(glob.glob(f"{d}/*.seed*.jsonl")):
        seed = re.search(r"\.seed(\d+)\.jsonl$", f).group(1)
        items = [json.loads(l) for l in open(f, encoding="utf-8")]
        assert len(items) == len(rows) and all(i["source"] == r["source"] for i, r in zip(items, rows)), f
        if judge == "deepseek":
            labs = [i["judge_label"] for i in items]
        else:
            p = d / f"rejudge_{judge}.seed{seed}.json"
            if not p.exists():
                return None
            labs = json.loads(p.read_text())
        out.append(labs)
    return out or None


def boot(fn, n_units, reps, rng):
    vals = []
    for _ in range(reps):
        idx = [rng.randrange(n_units) for _ in range(n_units)]
        vals.append(fn(idx))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="eval_runs/test")
    ap.add_argument("--out", default="eval_runs/results_tables.md")
    ap.add_argument("--fig", default="figures/results_test_unseen.png")
    ap.add_argument("--reps", type=int, default=5000)
    a = ap.parse_args()
    rng = random.Random(0)
    md, js = [], {}
    fig_data = {}
    for ds in ("test_unseen", "test_seen"):
        rows = [json.loads(l) for l in open(f"data/{ds}.jsonl", encoding="utf-8")]
        hum = [r["origin"] in HUMAN for r in rows]
        md.append(f"\n## {ds}  (n={len(rows)}, human rows={sum(hum)})\n")
        for judge, jname in JUDGES.items():
            have = {r: load(a.root, r, ds, judge, rows) for g in GROUPS.values() for r in g}
            if not all(have.values()):
                md.append(f"\n### judge {jname}: not available for {[r for r, v in have.items() if not v]}\n")
                continue
            md.append(f"\n### judge: {jname}\n\n#### per run (mean over 3 generation seeds; ± = sd over generation seeds)\n")
            md.append("| run | IMA all | literal all | IMA human | literal human | judge coverage |\n|---|---|---|---|---|---|")
            per_run = {}
            for g, runs in GROUPS.items():
                for r in runs:
                    cell = {}
                    for sub, mask in (("all", [True] * len(rows)), ("human", hum)):
                        ima, lit = [], []
                        for labs in have[r]:
                            sel = [l for l, m in zip(labs, mask) if m and l is not None]
                            ima.append(sum(l in IMA for l in sel) / len(sel)); lit.append(sum(l == "literal" for l in sel) / len(sel))
                        cell[sub] = (st.fmean(ima), st.stdev(ima) if len(ima) > 1 else 0.0, st.fmean(lit), st.stdev(lit) if len(lit) > 1 else 0.0, ima, lit)
                    per_run[r] = cell
                    cov = st.fmean(l is not None for labs in have[r] for l in labs)
                    md.append(f"| {r} | {cell['all'][0]:.3f} ± {cell['all'][1]:.3f} | {cell['all'][2]:.3f} ± {cell['all'][3]:.3f} | "
                              f"{cell['human'][0]:.3f} ± {cell['human'][1]:.3f} | {cell['human'][2]:.3f} ± {cell['human'][3]:.3f} | {cov:.3f} |")
            md.append("\n#### by model (mean ± sd; grpo/abl: sd over the 3 training seeds, base/sft1: sd over 3 generation seeds)\n")
            md.append("| model | IMA all | literal all | IMA human | literal human |\n|---|---|---|---|---|")
            for g, runs in GROUPS.items():
                row = []
                for sub in ("all", "human"):
                    if len(runs) > 1:
                        ima = [per_run[r][sub][0] for r in runs]; lit = [per_run[r][sub][2] for r in runs]
                    else:
                        ima, lit = per_run[runs[0]][sub][4], per_run[runs[0]][sub][5]
                    row.append((st.fmean(ima), st.stdev(ima), st.fmean(lit), st.stdev(lit)))
                    fig_data[(ds, judge, g, sub)] = row[-1]
                md.append(f"| {PRETTY[g]} | {row[0][0]:.3f} ± {row[0][1]:.3f} | {row[0][2]:.3f} ± {row[0][3]:.3f} | {row[1][0]:.3f} ± {row[1][1]:.3f} | {row[1][2]:.3f} ± {row[1][3]:.3f} |")
            # paired bootstrap of grpo - sft1 and grpo - abl IMA
            def item_ima(run_names):  # per item: mean over gen seeds and runs of IMA
                acc = [[0.0, 0] for _ in rows]
                for r in run_names:
                    for labs in have[r]:
                        for i, l in enumerate(labs):
                            if l is not None:
                                acc[i][0] += l in IMA; acc[i][1] += 1
                return [x / n if n else float("nan") for x, n in acc]
            idiom_ids = {}
            for i, r in enumerate(rows):
                idiom_ids.setdefault(r.get("idiom", r["source"]), []).append(i)
            clusters = list(idiom_ids.values())
            md.append("\n#### IMA differences with paired bootstrap 95% CI\n")
            md.append("| contrast | subset | diff | CI (items) | CI (idiom clusters) |\n|---|---|---|---|---|")
            for ga, gb in (("grpo", "sft1"), ("grpo", "abl"), ("grpo", "base"), ("sft1", "base")):
                A, B = item_ima(GROUPS[ga]), item_ima(GROUPS[gb])
                for sub, mask in (("all", [True] * len(rows)), ("human", hum)):
                    idx_all = [i for i, m in enumerate(mask) if m and A[i] == A[i] and B[i] == B[i]]
                    d = [A[i] - B[i] for i in range(len(rows))]
                    point = st.fmean(d[i] for i in idx_all)
                    ci_i = boot(lambda ix: st.fmean(d[idx_all[k]] for k in ix), len(idx_all), a.reps, rng)
                    cl = [[i for i in c if i in set(idx_all)] for c in clusters]
                    cl = [c for c in cl if c]
                    ci_c = boot(lambda ix: st.fmean(x for k in ix for x in (d[i] for i in cl[k])), len(cl), a.reps, rng)
                    md.append(f"| {PRETTY[ga]} − {PRETTY[gb]} | {sub} | {point:+.3f} | [{ci_i[0]:+.3f}, {ci_i[1]:+.3f}] | [{ci_c[0]:+.3f}, {ci_c[1]:+.3f}] |")
                    js[f"{ds}|{judge}|{ga}-{gb}|{sub}"] = {"diff": point, "ci_items": ci_i, "ci_idioms": ci_c}
            # per training seed vs sft1
            md.append("\n#### each GRPO training seed − SFT (IMA, item bootstrap CI)\n\n| run | subset | diff | CI |\n|---|---|---|---|")
            B = item_ima(["sft1"])
            for r in GROUPS["grpo"] + GROUPS["abl"]:
                A = item_ima([r])
                for sub, mask in (("all", [True] * len(rows)), ("human", hum)):
                    idx = [i for i, m in enumerate(mask) if m and A[i] == A[i] and B[i] == B[i]]
                    d = [A[i] - B[i] for i in range(len(rows))]
                    ci = boot(lambda ix: st.fmean(d[idx[k]] for k in ix), len(idx), a.reps, rng)
                    md.append(f"| {r} | {sub} | {st.fmean(d[i] for i in idx):+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")
    Path(a.out).write_text("\n".join(md))
    Path(a.out).with_suffix(".json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))
    # figure: test_unseen only (confirmatory)
    ds = "test_unseen"
    judges = [j for j in JUDGES if (ds, j, "grpo", "all") in fig_data]
    if judges:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        w = 0.8 / len(judges)
        for r, (metric, mi) in enumerate((("IMA (higher is better)", 0), ("literal rate (lower is better)", 2))):
            for c, sub in enumerate(("all", "human")):
                ax = axes[r][c]
                for k, j in enumerate(judges):
                    ys = [fig_data[(ds, j, g, sub)][mi] for g in GROUPS]
                    es = [fig_data[(ds, j, g, sub)][mi + 1] for g in GROUPS]
                    ax.bar([x + k * w for x in range(len(GROUPS))], ys, w, yerr=es, capsize=3, label=JUDGES[j])
                ax.set_xticks([x + w * (len(judges) - 1) / 2 for x in range(len(GROUPS))])
                ax.set_xticklabels([PRETTY[g] for g in GROUPS], fontsize=8)
                ax.set_title(f"{metric} - {'all rows' if sub == 'all' else 'human rows (117)'}", fontsize=10)
                ax.grid(axis="y", alpha=0.3)
        axes[0][0].legend(fontsize=7)
        fig.suptitle("test_unseen (confirmatory), mean ± sd over 3 training seeds (GRPO) / 3 generation seeds (base, SFT)", fontsize=10)
        fig.tight_layout()
        Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.fig, dpi=140)
        print("wrote", a.fig)


if __name__ == "__main__":
    main()
