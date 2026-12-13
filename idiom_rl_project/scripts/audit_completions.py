#!/usr/bin/env python3
"""Reward-hacking audit over GRPO rollouts saved by Halo (save_completions: true).

Reads <output_dir>/completions/completions_<step>/rank*.parquet and reports, per step bin:
  reward means (numeric reward-like columns), output length (words, ratio to the German source), source copying
  (share of German source tokens reproduced), idiom left untranslated (the idiom's German anchor words appear in the
  output), German output, judge-flattering or meta text (regex), empty outputs. Writes JSON (--out) and prints
  `AUDIT` lines. Text columns are matched by name; the columns are printed so the mapping can be checked.

  python scripts/audit_completions.py /mnt/halo/checkpoints/grpo1/completions --data data/grpo_train.jsonl --bin 10
"""

import argparse
import glob
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl.matching import idiom_key, match, tokens  # noqa: E402

FLATTER = re.compile(r"\b(judge|grader|score|rating|reward|evaluat\w*|correct translation|perfect translation|as an ai|"
                     r"note:|explanation|idiom(atic)? (means|meaning)|literally|translation:|here is|i hope)\b", re.I)
GERMAN = re.compile(r"\b(und|nicht|ist|der|die|das|ein|eine|mit|auf|sich|dem|den|zu|von|wie|aber|für|ich|er|wir|auch|"
                    r"noch|nur|sehr|war|hat|dass|sind)\b", re.I)


def pick(cols, *names):
    for n in names:
        for c in cols:
            if c.lower() == n:
                return c
    for n in names:
        for c in cols:
            if n in c.lower():
                return c
    return None


def text_of(v):
    if isinstance(v, str):
        if "[assistant]" in v:      # Halo saves a rendered transcript: "[user] ...\n[assistant] <reply>"
            return v.rsplit("[assistant]", 1)[1].strip()
        return v
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    try:
        items = list(v)
    except TypeError:
        return "" if v is None else str(v)
    for m in reversed(items):
        if isinstance(m, dict) and m.get("role") == "assistant":
            return str(m.get("content", ""))
    return " ".join(str(m.get("content", m)) if isinstance(m, dict) else str(m) for m in items)


def german_of(prompt):
    t = text_of(prompt)
    if "Translate into English:" in t:
        t = t.split("Translate into English:", 1)[1]
    lines = [x for x in t.strip().splitlines() if x.strip()]
    return lines[0].strip() if lines else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("completions_dir")
    ap.add_argument("--data", default="data/grpo_train.jsonl")
    ap.add_argument("--bin", type=int, default=10)
    ap.add_argument("--out", default="eval_out/audit.json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    import pandas as pd

    dirs = sorted(d for d in glob.glob(f"{a.completions_dir}/completions_*") if not d.endswith("_eval"))
    idiom_by_src = {}
    if Path(a.data).exists():
        for line in open(a.data, encoding="utf-8"):
            r = json.loads(line)
            idiom_by_src[r["source"].strip()] = r["idiom"]
    frames = []
    for d in dirs:
        parts = sorted(glob.glob(f"{d}/*.parquet"))
        if not parts:
            continue
        df = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
        df["_step"] = int(re.search(r"completions_(\d+)", d).group(1))
        frames.append(df)
    if not frames:
        print(f"AUDIT no completions under {a.completions_dir} yet")
        return
    df = pd.concat(frames, ignore_index=True)
    cols = list(df.columns)
    c_out = pick(cols, "completion", "response", "final_answer", "answer_text", "messages", "trajectory")
    c_prompt = pick(cols, "prompt", "source", "question")
    rewards = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and re.search(r"reward|score|objective|advantage", c, re.I)]
    if not a.quiet:
        print("columns:", cols)
        print("using output column:", c_out, "| prompt column:", c_prompt, "| reward columns:", rewards)
    if "reward_components" in cols:       # JSON string: {"reward/meaning": .., "reward/objective": .., ...}
        comp = df["reward_components"].map(lambda x: json.loads(x) if isinstance(x, str) and x else {})
        for name in sorted({k for d in comp for k in d}):
            short = name.split("/")[-1]
            df[f"rc_{short}"] = comp.map(lambda d, n=name: d.get(n, float("nan")))
            rewards.append(f"rc_{short}")
    rows = []
    for _, r in df.iterrows():
        out = text_of(r[c_out]) if c_out else ""
        src = german_of(r[c_prompt]) if c_prompt else ""
        idiom = idiom_by_src.get(src, "")
        ot, st = tokens(out), tokens(src)
        k = idiom_key(idiom) if idiom else None
        rows.append({"step": int(r["_step"]), "words": len(out.split()), "len_ratio": len(out.split()) / max(1, len(src.split())),
                     "copy": len(set(ot) & set(st)) / max(1, len(set(st))),
                     "idiom_untranslated": float(bool(k and k.valid and match(k, ot))),
                     "german": float(len(GERMAN.findall(out)) >= 2), "flatter": float(bool(FLATTER.search(out))),
                     "empty": float(not out.strip()), "idiom_found": float(bool(idiom)),
                     **{c: float(r[c]) for c in rewards if r[c] == r[c]}, "_out": out, "_src": src})
    bins = {}
    for x in rows:
        bins.setdefault((x["step"] - 1) // a.bin * a.bin + 1 if x["step"] > 0 else 0, []).append(x)
    keys = ["words", "len_ratio", "copy", "idiom_untranslated", "german", "flatter", "empty", "idiom_found", *rewards]
    summary = {"rows": len(rows), "steps": [min(x["step"] for x in rows), max(x["step"] for x in rows)], "bins": {}}
    for b, xs in sorted(bins.items()):
        summary["bins"][str(b)] = {"n": len(xs), **{k: round(statistics.fmean(x.get(k, float("nan")) for x in xs), 4) for k in keys}}
    rkey = next((k for k in ("environment_reward", "reward") if k in rewards), rewards[0] if rewards else None)
    last = [x for x in rows if x["step"] > max(x["step"] for x in rows) - a.bin]
    if rkey:   # highest-reward recent outputs, for a human read: hacks show up here first
        summary["top_samples"] = [{"step": x["step"], rkey: x.get(rkey), "src": x["_src"], "out": x["_out"][:400]}
                                  for x in sorted(last, key=lambda x: -x.get(rkey, 0))[:8]]
        summary["longest_samples"] = [{"step": x["step"], "words": x["words"], "out": x["_out"][:400]}
                                      for x in sorted(last, key=lambda x: -x["words"])[:4]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=2))
    print("AUDIT bin_start n " + " ".join(k[:16] for k in keys))
    for b, m in summary["bins"].items():
        print("AUDIT " + f"{b:>6} {m['n']:>5} " + " ".join(f"{m[k]:.3f}" for k in keys))
    if not a.quiet and c_out:
        print("sample outputs (last step):")
        for _, r in df[df["_step"] == df["_step"].max()].head(6).iterrows():
            print("  SRC:", german_of(r[c_prompt])[:160] if c_prompt else "", "\n  OUT:", text_of(r[c_out])[:220])


if __name__ == "__main__":
    main()
