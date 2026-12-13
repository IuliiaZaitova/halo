#!/usr/bin/env python3
"""One command that scores a model on idiom translation.

  python scripts/eval.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/test_unseen.jsonl --seeds 0 1 2

Generates with vLLM (offline engine, inside the Halo image) or, with --server-url, against any
OpenAI-compatible server. Scores every output with:

  * idiom-meaning accuracy (IMA, primary): share of outputs an EVAL judge labels `figurative` or `paraphrase`
    under the 4-label scheme figurative / literal / paraphrase / wrong. The eval judge must be a different
    model family from the training judge, with independent human validation still pending.
  * literal rate: judge label `literal`, plus the rule-based literal-keyword hit from idiom_rl.reward
  * chrF++ (sacrebleu) and, with --comet, COMET-22 (Unbabel/wmt22-comet-da) against the reference
  * gate failures from idiom_rl.reward (empty, meta text, non-English, length, source copy)

Reports mean and a 95% item-bootstrap CI per seed, then mean +/- sd across seeds. Writes outputs and metrics
under --out. Optional external set: --external-idiom-s2t reads the 250 German idiom sentences of idiom_s2t
(CC BY-NC 4.0) from GitHub at runtime for evaluation only; nothing is saved into this repo.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
import concurrent.futures as cf
import io
import json
import os
import random
import re
import statistics
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl.env_prompt import SYSTEM_PROMPT  # noqa: E402
from idiom_rl.judge import ApiJudge, LABELS, LocalVllmJudge  # noqa: E402,F401
from idiom_rl.reward import Item, chrf, grade  # noqa: E402

IDIOM_S2T_XLSX = "https://raw.githubusercontent.com/IuliiaZaitova/idiom_s2t/main/translations/translations_de2en_idioms.xlsx"


def load_rows(args) -> list[dict]:
    if args.external_idiom_s2t:
        import pandas as pd  # in the Halo image

        with urllib.request.urlopen(IDIOM_S2T_XLSX, timeout=120) as resp:
            df = pd.read_excel(io.BytesIO(resp.read()))
        return [
            {"prompt": f"Translate into English:\n{r.Original_text}", "answer": r.Gold_translation,
             "source": r.Original_text, "idiom": getattr(r, "Idiom", ""), "literal_keywords": "[]"}
            for r in df.itertuples()
        ]
    path = Path(args.data)
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[: args.limit] if args.limit else rows


def generate(args, rows: list[dict], seed: int) -> list[str]:
    msgs = [[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["prompt"]}] for r in rows]
    if args.server_url:
        return [_chat(args.server_url, os.environ.get(args.server_key_env, "EMPTY"), args.model, m,
                      args.temperature, seed, args.max_tokens) for m in msgs]
    from vllm import LLM, SamplingParams  # in the Halo image

    llm = LLM(model=args.model, seed=seed, max_model_len=2048, gpu_memory_utilization=0.85)
    params = SamplingParams(temperature=args.temperature, top_p=1.0, max_tokens=args.max_tokens, seed=seed)
    outs = llm.chat(msgs, params)
    return [o.outputs[0].text.strip() for o in outs]


def _chat(base_url, key, model, messages, temperature, seed, max_tokens, json_mode=False) -> str:
    body = {"model": model, "messages": messages, "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)["choices"][0]["message"]["content"].strip()
        except Exception:
            if attempt == 3:
                raise
    return ""


def make_api_judge(args):
    if not args.judge_base_url:
        return None
    return ApiJudge(args.judge_model, base_url=args.judge_base_url, api_key=os.environ.get(args.judge_key_env, ""),
                    purpose="eval_judge")


def judge_labels(args, rows: list[dict], hyps: list[str]) -> list[str | None]:
    """Keyless by default: a local open-weights judge in vLLM. An API/server judge is used only when
    --judge-base-url is given (never required to rerun the eval)."""
    if args.no_judge:
        return [None] * len(rows)
    api = make_api_judge(args)
    if api is not None:
        with cf.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
            return list(ex.map(lambda rh: api.label(rh[0]["source"], rh[0].get("idiom", ""), rh[0]["answer"], rh[1])[0],
                               zip(rows, hyps)))
    judge = LocalVllmJudge(args.judge_local_model)
    out = judge.label_many([(r["source"], r.get("idiom", ""), r["answer"], h) for r, h in zip(rows, hyps)])
    del judge
    return [lab for lab, _ in out]


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def score(args, rows, hyps, labels=None) -> tuple[dict, list[dict]]:
    if labels is None:
        labels = judge_labels(args, rows, hyps)
    if not rows or len(rows) != len(hyps) or len(labels) != len(rows):
        raise ValueError("Empty or misaligned evaluation")
    if not args.no_judge and any(l not in LABELS for l in labels):
        raise ValueError("Incomplete judge coverage. Check endpoint, credentials and model output.")
    per_item, cols = [], {"ima": [], "judge_literal": [], "rule_literal": [], "gate_fail": [], "chrf_local": []}
    for r, h, lab in zip(rows, hyps, labels):
        kws = json.loads(r.get("literal_keywords") or "[]")
        g = grade(h, Item(source=r["source"], reference=r["answer"], idiom=r.get("idiom", ""),
                          literal_keywords=[k.lower() for k in kws]))
        cols["rule_literal"].append(float(g.literal_hit))
        cols["gate_fail"].append(float(not all(g.gates.values())))
        cols["chrf_local"].append(chrf(h, r["answer"]))
        if lab is not None:
            cols["ima"].append(float(lab in ("figurative", "paraphrase")))
            cols["judge_literal"].append(float(lab == "literal"))
        per_item.append({"source": r["source"], "reference": r["answer"], "hyp": h, "judge_label": lab,
                         "gates": g.gates, "rule_literal": g.literal_hit})
    metrics = {k: {"mean": statistics.fmean(v), "ci95": bootstrap_ci(v), "n": len(v)} for k, v in cols.items() if v}
    metrics["judge_coverage"] = sum(lab is not None for lab in labels) / max(1, len(labels))
    try:
        import sacrebleu

        metrics["chrf++"] = sacrebleu.corpus_chrf(hyps, [[r["answer"] for r in rows]], word_order=2).score
    except ImportError:
        pass
    if args.comet:
        from comet import download_model, load_from_checkpoint

        model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        data = [{"src": r["source"], "mt": h, "ref": r["answer"]} for r, h in zip(rows, hyps)]
        metrics["comet22"] = float(model.predict(data, batch_size=32, gpus=1).system_score)
    return metrics, per_item


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/test_unseen.jsonl")
    ap.add_argument("--external-idiom-s2t", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--server-url", default="")
    ap.add_argument("--server-key-env", default="VLLM_API_KEY")
    ap.add_argument("--judge-base-url", default=os.environ.get("EVAL_JUDGE_BASE_URL", ""))
    ap.add_argument("--judge-model", default=os.environ.get("EVAL_JUDGE_MODEL", ""))
    ap.add_argument("--judge-key-env", default="EVAL_JUDGE_API_KEY")
    ap.add_argument("--judge-local-model", default=os.environ.get("EVAL_JUDGE_LOCAL_MODEL", "google/gemma-4-31B-it"),
                    help="open-weights judge run in vLLM when no --judge-base-url is given (the keyless default)")
    ap.add_argument("--no-judge", action="store_true", help="skip the LLM judge (chrF/COMET/rule metrics only)")
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--out", default="eval_out")
    ap.add_argument("--_generate", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._generate:
        path = Path(args._generate)
        rows = json.loads(path.read_text())
        path.write_text(json.dumps(generate(args, rows, args.seeds[0])))
        return
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Duplicate sampling seed")
    if not args.no_judge and args.judge_base_url and not args.judge_model:
        ap.error("Specify --judge-model for an API judge")

    rows = load_rows(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    per_seed = {}
    if not rows:
        ap.error("No evaluation rows")
    batches = []
    for seed in args.seeds:
        if args.server_url:
            batch = generate(args, rows, seed)
        else:
            # One process per seed preserves the original engine seed and frees VRAM on exit.
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "batch.json"
                path.write_text(json.dumps(rows))
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--model", args.model,
                                "--seeds", str(seed), "--max-tokens", str(args.max_tokens),
                                "--temperature", str(args.temperature), "--_generate", str(path)], check=True)
                batch = json.loads(path.read_text())
        if len(batch) != len(rows):
            raise ValueError("Generator returned the wrong number of hypotheses")
        batches.append(batch)
    flat = [h for batch in batches for h in batch]
    keys = [(r["source"], r.get("idiom",""), r["answer"], h) for r,h in zip(rows*len(batches),flat)]
    unique = dict(zip(keys, rows*len(batches)))
    (out / f"{tag}.generated.json").write_text(json.dumps(batches, ensure_ascii=False))
    labels = judge_labels(args, list(unique.values()), [key[-1] for key in unique])
    lookup = dict(zip(unique, labels, strict=True))
    for n,(seed,hyps) in enumerate(zip(args.seeds,batches)):
        labs = [lookup[k] for k in keys[n*len(rows):(n+1)*len(rows)]]
        metrics, items = score(args, rows, hyps, labs)
        per_seed[seed] = metrics
        with (out / f"{tag}.seed{seed}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = {"temperature": args.temperature, "max_tokens": args.max_tokens,
               "judge": None if args.no_judge else (args.judge_model if args.judge_base_url else args.judge_local_model),
               "model": args.model, "data": "idiom_s2t (runtime)" if args.external_idiom_s2t else args.data,
               "n_items": len(rows), "seeds": args.seeds, "per_seed": per_seed, "across_seeds": {}}
    for key in ("ima", "judge_literal", "rule_literal", "gate_fail"):
        vals = [m[key]["mean"] for m in per_seed.values() if key in m]
        if vals:
            summary["across_seeds"][key] = {"mean": statistics.fmean(vals),
                                            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    (out / f"{tag}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["across_seeds"], indent=2))


if __name__ == "__main__":
    main()
