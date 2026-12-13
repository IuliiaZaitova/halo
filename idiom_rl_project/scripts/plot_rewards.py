"""Plot GRPO reward curves from Halo train.log files (per-step metric dicts printed by the HF Trainer).

  python scripts/plot_rewards.py runs/grpo1/train.log runs/grpo_abl_ref/train.log --out figures/grpo_rewards.png
Each log -> one line per metric: total reward, judge 'meaning' and rule 'objective' components (when logged),
completion length; a 10-step moving average on top of the raw values.
"""
import argparse
import ast
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse(path):
    rows = []
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"(\{'loss':.*\})", line)
        if not m:
            continue
        try:
            d = ast.literal_eval(m.group(1))
        except Exception:
            continue
        rows.append({k: float(v) for k, v in d.items() if isinstance(v, (int, float, str)) and re.fullmatch(r"-?[\d.e+-]+", str(v))})
    return rows


def ma(xs, k=10):
    return [sum(xs[max(0, i - k + 1): i + 1]) / len(xs[max(0, i - k + 1): i + 1]) for i in range(len(xs))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="figures/grpo_rewards.png")
    a = ap.parse_args()
    runs = {Path(p).parent.name: parse(p) for p in a.logs}
    keys = sorted({k for rows in runs.values() for r in rows for k in r})
    want = ["reward"] + [k for k in keys if re.search(r"reward.*(meaning|objective)", k)] + \
           [k for k in keys if re.search(r"completions?/mean_length|mean_completion_length|completion_length", k)][:1]
    want = [k for k in want if k in keys]
    fig, axes = plt.subplots(1, len(want), figsize=(5 * len(want), 3.6), squeeze=False)
    for ax, k in zip(axes[0], want):
        for name, rows in runs.items():
            ys = [r[k] for r in rows if k in r]
            if not ys:
                continue
            line, = ax.plot(range(1, len(ys) + 1), ys, alpha=0.25)
            ax.plot(range(1, len(ys) + 1), ma(ys), color=line.get_color(), label=name)
        ax.set_title(k); ax.set_xlabel("step"); ax.grid(alpha=0.3)
    axes[0][0].legend()
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out, "metrics:", want, {n: len(r) for n, r in runs.items()})
    print("available keys:", [k for k in keys if "reward" in k or "length" in k])


if __name__ == "__main__":
    main()
