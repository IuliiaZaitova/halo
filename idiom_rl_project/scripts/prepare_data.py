#!/usr/bin/env python3
"""Build the German->English idiom dataset at runtime from openly licensed sources. Everything lands in ./data
(git-ignored). Nothing from idiom_s2t / Idioms-InContext-MT (CC BY-NC 4.0) is written to disk or to the dataset:
it is fetched into memory by `contamination` and `items` only to drop overlapping idioms and near-duplicate sentences.

Sources (all attributable, none NC):
  * English Wiktionary via kaikki.org: idioms, English meanings, example sentences with translations (CC BY-SA 4.0 / GFDL)
  * Tatoeba: German sentences that contain an idiom plus a human English translation (CC BY 2.0 FR; per-row ids kept)
  * optional OpenAI step: generated extra sentences, idiomatic equivalents, and a figurative-use check (cost-logged)

Stages, in order (CPU only except where marked [API]):
  inventory      idioms + meanings + Wiktionary example sentences           -> idioms.jsonl, items_wiktionary.jsonl
  contamination  drop idioms that overlap the idiom_s2t eval sentences (read at runtime)
  split          group idioms (inflection/variant families stay together), hash-split train/dev/test_unseen
  tatoeba        match idioms in Tatoeba German sentences                   -> items_tatoeba.jsonl
  enrich  [API]  idiomatic English equivalent + literal-gloss keywords per idiom
  verify_equiv [API] second-opinion check of each equivalent; wrong ones are blanked (OPENROUTER_API_KEY or OPENAI_API_KEY)
  generate [API] extra sentences for train idioms (and --fresh for test idioms, a different seed)
  items          merge sources, dedupe, filter, drop s2t near-duplicates     -> items.jsonl
  check   [API]  LLM check of each item (figurative use? faithful translation?) -> check_flags.jsonl
  build          Halo-format files + dataset card
  spotcheck      random sample for manual review

`python scripts/prepare_data.py offline` runs every stage that needs no API key.
Uploading to the Hugging Face Hub is deliberately not done here.
"""

from __future__ import annotations

import argparse
import bz2
import collections
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idiom_rl import llm  # noqa: E402
from idiom_rl.env_prompt import SYSTEM_PROMPT  # noqa: E402
from idiom_rl.matching import IdiomKey, idiom_key, match, stem, tokens  # noqa: E402

KAIKKI = "https://kaikki.org/dictionary/German/pos-{pos}/kaikki.org-dictionary-German-by-pos-{pos}.jsonl"
KAIKKI_POS = ("verb", "phrase", "proverb")
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/{lang}/{name}.tsv.bz2"
IDIOM_S2T_XLSX = "https://raw.githubusercontent.com/IuliiaZaitova/idiom_s2t/main/translations/translations_de2en_idioms.xlsx"
UA = {"User-Agent": "halo-idiom-rl-data-prep/0.2"}
SKIP_TAGS = {"vulgar", "offensive", "obsolete", "dated", "archaic", "rare", "slang-vulgar", "derogatory"}
SKIP_GLOSS = re.compile(r"^(alternative|inflection|misspelling|abbreviation|obsolete|dated|nonstandard|"
                        r"eye dialect|contraction|superseded|singular|plural|synonym of|initialism)", re.I)
EN_STOP = {"the", "and", "for", "with", "from", "that", "this", "have", "has", "had", "are", "was", "were", "will",
           "one", "not", "its", "his", "her", "their", "something", "someone", "somebody", "especially", "often",
           "used", "usually", "very", "into", "out", "off", "about", "over", "than", "than", "who", "what"}
KW_STOP = {"the", "to", "of", "on", "and", "one", "his", "her", "its", "up", "out", "off", "for", "with"}
LICENSES = {"wiktionary": "CC BY-SA 4.0", "tatoeba": "CC BY 2.0 FR", "synthetic": "generated (open-weights model, see generated_with); CC BY-SA 4.0 with the dataset"}


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300)


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def en_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w not in EN_STOP]


def en_stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def gloss_overlap(gloss: str, translation: str) -> int:
    """How many English content words of the idiom's meaning also appear in the translation (figurative-sense signal)."""
    g = {en_stem(w) for w in en_words(re.sub(r"\([^)]*\)", " ", gloss))}
    t = {en_stem(w) for w in en_words(translation)}
    return len(g & t)


def literal_keywords_from_gloss(gloss: str) -> list[str]:
    m = re.search(r"literally,?\s+([^)]+)", gloss, re.I)
    return sorted({en_stem(w) for w in en_words(m.group(1))})[:4] if m else []


def equivalent_candidate(gloss: str) -> str | None:
    """First short alternative of the meaning, parentheses removed. A candidate only: verified by `enrich`."""
    head = re.sub(r"\([^)]*\)", "", gloss).strip(" ;,")
    first = re.split(r"[;,]", head)[0].strip()
    return first if first and len(first.split()) <= 6 and not SKIP_GLOSS.match(first) else None


# --- stage: inventory ---


def stage_inventory(args) -> None:
    entries: dict[str, dict] = {}
    alias_of: dict[str, str] = {}
    for pos in KAIKKI_POS:
        url = KAIKKI.format(pos=pos)
        print(f"streaming {url}", file=sys.stderr)
        with _open(url) as resp:
            for raw in resp:
                d = json.loads(raw)
                word = d.get("word", "")
                if " " not in word:
                    continue
                for sense in d.get("senses", []):
                    tags = set(sense.get("tags", []))
                    gl = (sense.get("glosses") or [""])[0]
                    if tags & SKIP_TAGS or not gl:
                        continue
                    alt = [a.get("word") for a in sense.get("alt_of", []) if a.get("word")]
                    if alt and word not in entries:
                        alias_of[word] = alt[0]
                    if "idiomatic" not in tags and not alt:
                        continue
                    if SKIP_GLOSS.match(gl) and not alt:
                        continue
                    e = entries.setdefault(word, {"idiom": word, "meaning_en": gl, "pos": pos, "examples": [],
                                                  "idiomatic": "idiomatic" in tags})
                    e["idiomatic"] = e["idiomatic"] or "idiomatic" in tags
                    for ex in sense.get("examples", []):
                        if ex.get("text") and (ex.get("english") or ex.get("translation")) and ex.get("bold_text_offsets"):
                            e["examples"].append({"de": ex["text"].strip(), "en": (ex.get("english") or ex["translation"]).strip(),
                                                  "type": ex.get("type", "example")})
                    break
    # Fold alternative forms into their canonical entry (they stay one group; their examples are kept).
    for word, canon in alias_of.items():
        if word in entries and canon in entries and word != canon:
            entries[canon]["examples"] += entries[word]["examples"]
            entries[canon].setdefault("aliases", []).append(word)
            del entries[word]
    idioms, items = [], []
    for word, e in sorted(entries.items()):
        if not e["idiomatic"]:
            continue
        idioms.append({"idiom": word, "meaning_en": e["meaning_en"], "pos": e["pos"], "aliases": e.get("aliases", []),
                       "equivalent_en_candidate": equivalent_candidate(e["meaning_en"]),
                       "literal_keywords": literal_keywords_from_gloss(e["meaning_en"]),
                       "source": "en.wiktionary.org via kaikki.org", "license": "CC BY-SA 4.0 / GFDL"})
        for k, ex in enumerate(e["examples"]):
            items.append({"source": "wiktionary", "idiom": word, "de": ex["de"], "en": ex["en"],
                          "attribution": f"https://en.wiktionary.org/wiki/{word.replace(' ', '_')}"})
    print("idioms", write_jsonl(Path(args.out) / "idioms.jsonl", idioms), "wiktionary examples",
          write_jsonl(Path(args.out) / "items_wiktionary.jsonl", items))


# --- stage: contamination ---


def content_words(text: str) -> set[str]:
    return {stem(t) for t in tokens(text) if len(t) > 2 and idiom_key(t).anchors}


def s2t_sentences() -> list[str]:
    import io

    import pandas as pd

    with _open(IDIOM_S2T_XLSX) as resp:   # in memory only, never saved
        df = pd.read_excel(io.BytesIO(resp.read()))
    return [str(x).strip() for x in df["Original_text"].dropna()]


def stage_contamination(args) -> None:
    rows = read_jsonl(Path(args.out) / "idioms.jsonl")
    bags = [{stem(t) for t in tokens(s)} for s in s2t_sentences()]
    kept, dropped = [], []
    for r in rows:
        k = idiom_key(r["idiom"])
        hit = k.valid and any(set(k.stems) <= bag for bag in bags)
        (dropped if hit else kept).append(r)
    write_jsonl(Path(args.out) / "idioms.jsonl", kept)
    write_jsonl(Path(args.out) / "idioms_dropped_overlap.jsonl", [{"idiom": r["idiom"]} for r in dropped])
    print(f"kept {len(kept)}, dropped {len(dropped)} idioms overlapping the external eval set")


# --- stage: split (group-aware) ---


def groups(idioms: list[dict]) -> dict[str, str]:
    """Union idioms whose anchor-stem sets are equal or nested (variants like 'jemandem einen Bären aufbinden' and
    'einen Bären aufbinden'), plus an idiom with its aliases, so a variant can never leak across splits."""
    names = [r["idiom"] for r in idioms]
    stems = {r["idiom"]: frozenset(idiom_key(r["idiom"]).stems) for r in idioms}
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for r in idioms:
        for a in r.get("aliases", []):
            if a in parent:
                union(r["idiom"], a)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa, sb = stems[a], stems[b]
            if sa and sb and len(min(sa, sb, key=len)) >= 2 and (sa <= sb or sb <= sa):
                union(a, b)
    return {n: find(n) for n in names}


def _bucket(key: str, seed: int) -> float:
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def stage_split(args) -> None:
    rows = read_jsonl(Path(args.out) / "idioms.jsonl")
    grp = groups(rows)
    for r in rows:
        r["group"] = grp[r["idiom"]]
        b = _bucket(r["group"], args.seed)
        r["split"] = "train" if b < args.train_frac else ("dev" if b < args.train_frac + args.dev_frac else "test_unseen")
    write_jsonl(Path(args.out) / "idioms.jsonl", rows)
    print("idioms by split", dict(collections.Counter(r["split"] for r in rows)), "groups", len(set(grp.values())))


# --- stage: tatoeba ---


def _tatoeba_file(out: Path, lang: str, name: str) -> Path:
    path = out / "cache" / f"{name}.tsv.bz2"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}", file=sys.stderr)
        with _open(TATOEBA.format(lang=lang, name=name)) as resp, path.open("wb") as f:
            f.write(resp.read())
    return path


def stage_tatoeba(args) -> None:
    out = Path(args.out)
    idioms = read_jsonl(out / "idioms.jsonl")
    links = collections.defaultdict(list)
    with bz2.open(_tatoeba_file(out, "deu", "deu-eng_links"), "rt", encoding="utf-8") as f:
        for line in f:
            a, b = line.rstrip("\n").split("\t")
            links[int(a)].append(int(b))
    deu, toks, idx = {}, {}, collections.defaultdict(list)
    with bz2.open(_tatoeba_file(out, "deu", "deu_sentences"), "rt", encoding="utf-8") as f:
        for line in f:
            i, _, text = line.rstrip("\n").split("\t", 2)
            i = int(i)
            if i not in links or "http" in text:
                continue
            tk = tokens(text)
            if not 4 <= len(tk) <= 30:
                continue
            deu[i], toks[i] = text, tk
            for p in {x[:4] for x in tk if len(x) >= 4}:
                idx[p].append(i)
    hits: dict[str, list[int]] = collections.defaultdict(list)
    for r in idioms:
        k = idiom_key(r["idiom"])
        if not k.valid:
            continue
        for i in min((idx.get(s[:4], []) for s in k.stems), key=len):
            if match(k, toks[i]):
                hits[r["idiom"]].append(i)
    need = {i for v in hits.values() for i in v}
    en_ids = {e for i in need for e in links[i]}
    eng = {}
    with bz2.open(_tatoeba_file(out, "eng", "eng_sentences"), "rt", encoding="utf-8") as f:
        for line in f:
            i, _, text = line.rstrip("\n").split("\t", 2)
            if int(i) in en_ids:
                eng[int(i)] = text
    by_idiom = {r["idiom"]: r for r in idioms}
    items = []
    rng = random.Random(args.seed)
    for idiom, ids in hits.items():
        rows = []
        for i in sorted(set(ids)):
            cands = [(e, eng[e]) for e in links[i] if e in eng]
            if not cands:
                continue
            nde = len(toks[i])
            e, en = min(cands, key=lambda c: abs(len(c[1].split()) - nde))
            rows.append({"source": "tatoeba", "idiom": idiom, "de": deu[i], "en": en,
                         "attribution": f"https://tatoeba.org/sentences/show/{i} (en {e})",
                         "gloss_overlap": gloss_overlap(by_idiom[idiom]["meaning_en"], en)})
        rng.shuffle(rows)
        items += rows[: args.tatoeba_cap]
    print("tatoeba idioms matched", len(hits), "items kept", write_jsonl(out / "items_tatoeba.jsonl", items))


# --- stages that call an OpenAI-compatible API (cost-logged) ---

ENRICH_PROMPT = """German idiom: "{idiom}"
Wiktionary meaning: "{meaning}"
Return JSON: {{"equivalent_en": <an established English idiom or fixed expression with the same meaning, or null if
there is none>, "literal_keywords": [<2-4 English content words a word-for-word translation of the German idiom
would use and a good translation would not>], "register": <"neutral"|"informal"|"formal"|"vulgar">}}"""

GEN_PROMPT = """You write training data for German-to-English translation of idioms.
German idiom: "{idiom}"  Meaning: "{meaning}"  English equivalent: {equiv}
Write {k} different natural German sentences (8-25 words) that use this idiom in its FIGURATIVE sense, inflected as
needed, in varied everyday contexts (no two with the same subject). For each give an accurate, fluent English
translation that conveys the idiom's meaning (use the English equivalent when it fits). Return JSON:
{{"items": [{{"de": "...", "en": "..."}}]}}"""

CHECK_PROMPT = """German sentence: {de}
Idiom it should contain: "{idiom}" (meaning: {meaning})
English translation: {en}
Return JSON: {{"idiom_used_figuratively": <true|false>, "translation_faithful": <true|false>,
"translation_conveys_idiom_meaning": <true|false>}}"""


def _model(args, role: str = "gen") -> str:
    """Generation/enrichment uses an open-weights model (clean provenance for released training text); the checker
    only emits labels, so it may be any strong model. --model or LLM_MODEL override both."""
    if args.model or os.environ.get("LLM_MODEL"):
        return args.model or os.environ["LLM_MODEL"]
    if llm.resolve_endpoint()[2] == "openrouter":
        return "deepseek/deepseek-v4.1-flash" if role == "gen" else "anthropic/claude-haiku-5.5"
    return "gpt-6-luna"


def pmap(fn, rows, workers: int):
    """Run fn over rows with a small thread pool; yields (row, result_or_exception) in completion order."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, r): r for r in rows}
        for fut in as_completed(futs):
            try:
                yield futs[fut], fut.result()
            except llm.BudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed item is skipped and reported
                yield futs[fut], exc


def stage_enrich(args) -> None:
    path = Path(args.out) / "idioms.jsonl"
    rows = read_jsonl(path)
    todo = [r for r in rows if r.get("equivalent_en_verified") is None][: args.limit or None]

    def one(r):
        return llm.parse_json(llm.chat([{"role": "user", "content": ENRICH_PROMPT.format(idiom=r["idiom"], meaning=r["meaning_en"])}],
                                       model=_model(args), purpose="enrich", max_tokens=300))

    failed = 0
    for r, reply in pmap(one, todo, args.workers):
        if isinstance(reply, Exception):
            failed += 1
            continue
        r["equivalent_en_verified"] = reply.get("equivalent_en") or ""
        kws = [str(x).lower() for x in reply.get("literal_keywords", []) if x][:4]
        r["literal_keywords"] = kws or r.get("literal_keywords", [])
        r["register"] = reply.get("register", "")
    write_jsonl(path, rows)
    print(f"enriched {len(todo) - failed}/{len(todo)}; total logged spend USD", round(llm.logged_total(), 4))


VERIFY_PROMPT = """German idiom: "{idiom}". Wiktionary meaning: "{meaning}".
Proposed English equivalent: "{equiv}".
Is the proposed expression an established English idiom or phrase that means the SAME thing as the German idiom
(not merely a related or opposite idea)? Return JSON: {{"same_meaning": <true|false>, "better_equivalent": <string or null>}}"""


def stage_verify_equiv(args) -> None:
    """Second-opinion check (different model family) of every enriched equivalent; wrong ones are blanked."""
    path = Path(args.out) / "idioms.jsonl"
    rows = read_jsonl(path)
    todo = [r for r in rows if r.get("equivalent_en_verified") and "equivalent_checked" not in r][: args.limit or None]

    def one(r):
        return llm.parse_json(llm.chat([{"role": "user", "content": VERIFY_PROMPT.format(
            idiom=r["idiom"], meaning=r["meaning_en"], equiv=r["equivalent_en_verified"])}],
            model=_model(args, "check"), purpose="verify_equiv", max_tokens=150))

    bad = 0
    for r, reply in pmap(one, todo, args.workers):
        if isinstance(reply, Exception):
            continue
        r["equivalent_checked"] = bool(reply.get("same_meaning"))
        if not r["equivalent_checked"]:
            bad += 1
            r["equivalent_en_rejected"] = r["equivalent_en_verified"]
            r["equivalent_en_verified"] = ""
    write_jsonl(path, rows)
    print(f"verified {len(todo)} equivalents, rejected {bad}; total logged spend USD", round(llm.logged_total(), 4))


def stage_generate(args) -> None:
    out = Path(args.out)
    target = "dev" if args.dev else ("test_unseen" if args.fresh else "train")
    idioms = [r for r in read_jsonl(out / "idioms.jsonl") if r.get("register") != "vulgar" and r["split"] == target]
    path = out / ("items_synthetic_dev.jsonl" if args.dev else "items_synthetic_fresh.jsonl" if args.fresh else "items_synthetic.jsonl")
    done = {x["idiom"] for x in read_jsonl(path)}
    todo = [r for r in idioms if r["idiom"] not in done][: args.limit or None]
    purpose = "generate_fresh" if args.fresh else "generate"

    def one(r):
        equiv = r.get("equivalent_en_verified") or r.get("equivalent_en_candidate") or "(none known)"
        return llm.parse_json(llm.chat([{"role": "user", "content": GEN_PROMPT.format(
            idiom=r["idiom"], meaning=r["meaning_en"], equiv=equiv, k=args.per_idiom)}],
            model=_model(args), purpose=purpose, max_tokens=1500))

    n = failed = 0
    with path.open("a", encoding="utf-8") as f:
        for r, reply in pmap(one, todo, args.workers):
            if isinstance(reply, Exception):
                failed += 1
                continue
            for it in reply.get("items", []):
                if isinstance(it, dict) and it.get("de") and it.get("en"):
                    n += 1
                    f.write(json.dumps({"source": "synthetic", "idiom": r["idiom"], "de": str(it["de"]).strip(), "en": str(it["en"]).strip(),
                                        "generated_with": _model(args), "fresh": bool(args.fresh),
                                        "attribution": "generated"}, ensure_ascii=False) + "\n")
            f.flush()
    print(f"generated {n} items for {len(todo) - failed}/{len(todo)} idioms; total logged spend USD", round(llm.logged_total(), 4))


def stage_check(args) -> None:
    out = Path(args.out)
    by_idiom = {r["idiom"]: r for r in read_jsonl(out / "idioms.jsonl")}
    path = out / "check_flags.jsonl"
    done = {x["id"] for x in read_jsonl(path)}
    todo = [i for i in read_jsonl(out / "items.jsonl") if i["id"] not in done][: args.limit or None]

    def one(it):
        r = by_idiom[it["idiom"]]
        return llm.parse_json(llm.chat([{"role": "user", "content": CHECK_PROMPT.format(
            de=it["de"], idiom=it["idiom"], meaning=r["meaning_en"], en=it["en"])}],
            model=_model(args, "check"), purpose="check", max_tokens=120))

    n = 0
    with path.open("a", encoding="utf-8") as f:
        for it, reply in pmap(one, todo, args.workers):
            if isinstance(reply, Exception):
                continue
            n += 1
            f.write(json.dumps({"id": it["id"], **{k: bool(reply.get(k)) for k in (
                "idiom_used_figuratively", "translation_faithful", "translation_conveys_idiom_meaning")}}) + "\n")
            f.flush()
    print(f"checked {n}/{len(todo)}; total logged spend USD", round(llm.logged_total(), 4))


# --- stage: items (merge, dedupe, filter) ---


def _norm(text: str) -> str:
    return " ".join(tokens(text))


def stage_items(args) -> None:
    out = Path(args.out)
    by_idiom = {r["idiom"]: r for r in read_jsonl(out / "idioms.jsonl")}
    raw = []
    for name in ("items_wiktionary", "items_tatoeba", "items_synthetic", "items_synthetic_fresh", "items_synthetic_dev"):
        raw += read_jsonl(out / f"{name}.jsonl")
    s2t_bags = [set(tokens(s)) for s in s2t_sentences()]
    seen, items, dropped = set(), [], collections.Counter()
    for it in raw:
        r = by_idiom.get(it["idiom"])
        if r is None:
            dropped["idiom_removed"] += 1
            continue
        de, en = it["de"].strip(), it["en"].strip()
        n_de, n_en = len(tokens(de)), len(en.split())
        key = _norm(de)
        bag = set(tokens(de))
        if key in seen:
            dropped["duplicate"] += 1
        elif not (4 <= n_de <= 40 and 3 <= n_en <= 60) or not 0.4 <= n_en / n_de <= 2.5:
            dropped["length"] += 1
        elif _norm(de) == _norm(en):
            dropped["copy"] += 1
        elif any(len(bag & b) / max(1, len(bag | b)) >= 0.6 for b in s2t_bags):
            dropped["near_duplicate_of_external_eval"] += 1
        else:
            seen.add(key)
            row = dict(it, de=de, en=en, group=r["group"], split=r["split"], meaning_en=r["meaning_en"],
                       equivalent_en=r.get("equivalent_en_verified") or "",
                       equivalent_en_candidate=r.get("equivalent_en_candidate") or "",
                       literal_keywords=[k for k in r.get("literal_keywords", []) if k not in KW_STOP and len(k) > 2],
                       license=LICENSES[it["source"]])
            if it["source"] == "tatoeba":
                row["tier"] = 1 if it.get("gloss_overlap", 0) >= 1 else 2
            row["id"] = hashlib.sha1(f"{row['idiom']}|{de}".encode()).hexdigest()[:12]
            items.append(row)
            continue
        # fallthrough: dropped
    print("items", write_jsonl(out / "items.jsonl", items), "dropped", dict(dropped))
    print("by source/split", dict(collections.Counter((i["source"], i["split"]) for i in items)))


# --- stage: build ---


def stage_build(args) -> None:
    out = Path(args.out)
    items = read_jsonl(out / "items.jsonl")
    flags = {x["id"]: x for x in read_jsonl(out / "check_flags.jsonl")}
    kept = []
    for it in items:
        fl = flags.get(it["id"])
        if fl and not (fl["idiom_used_figuratively"] and fl["translation_faithful"] and fl["translation_conveys_idiom_meaning"]):
            continue
        if not fl and args.require_checked:
            continue
        if it["source"] == "tatoeba" and it.get("tier") == 2 and not args.include_tier2 and not fl:
            continue                       # no figurative-use signal and no LLM check: too likely a literal use
        kept.append(it)

    def row(it):
        return {"prompt": f"Translate into English:\n{it['de']}", "answer": it["en"], "source": it["de"], "idiom": it["idiom"],
                "literal_keywords": json.dumps(it["literal_keywords"], ensure_ascii=False), "meaning_en": it["meaning_en"],
                "equivalent_en": it["equivalent_en"] or it["equivalent_en_candidate"], "origin": it["source"], "id": it["id"]}

    sft, grpo, dev, test_unseen, test_seen = [], [], [], [], []
    per_idiom = collections.defaultdict(list)
    for it in kept:
        per_idiom[it["idiom"]].append(it)
    for idiom, rows in per_idiom.items():
        rows.sort(key=lambda it: _bucket(it["id"], args.seed))
        sp = rows[0]["split"]
        if sp == "dev":
            dev += [row(x) for x in rows]
        elif sp == "test_unseen":
            test_unseen += [row(x) for x in rows]
        else:
            if len(rows) >= 3:
                test_seen.append(row(rows.pop()))            # one held-out sentence for a seen idiom
            for j, x in enumerate(rows):
                if j % 2 == 0:
                    sft.append({"prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                                           {"role": "user", "content": f"Translate into English:\n{x['de']}"},
                                           {"role": "assistant", "content": x["en"]}], "idiom": idiom, "id": x["id"]})
                else:
                    grpo.append(row(x))
    sets = {"sft_train": sft, "grpo_train": grpo, "dev": dev, "test_unseen": test_unseen, "test_seen": test_seen}
    for name, rows in sets.items():
        print(f"{name:12s}", write_jsonl(out / f"{name}.jsonl", rows))
    leak = ({r["idiom"] for r in dev + test_unseen}) & ({r["idiom"] for r in grpo + test_seen} | {r["idiom"] for r in sft})
    assert not leak, f"idiom leakage between splits: {sorted(leak)[:5]}"
    train_groups = {x["group"] for x in kept if x["split"] == "train"}
    test_groups = {x["group"] for x in kept if x["split"] == "test_unseen"}
    assert not train_groups & test_groups
    (out / "DATASET_CARD.md").write_text(CARD.format(**{k: len(v) for k, v in sets.items()},
                                                    idioms=len(per_idiom)), encoding="utf-8")
    print("idioms with items:", len(per_idiom), "| splits are idiom-disjoint (asserted)")


CARD = """# German-English idiom translation pairs (draft dataset card)

Sentence-level German->English pairs for sentences that contain a German idiom, split **by idiom**: the dev and
`test_unseen` idioms (and all variants of them) never occur in train. Splits: sft_train {sft_train}, grpo_train
{grpo_train}, dev {dev}, test_unseen {test_unseen}, test_seen {test_seen} (new sentences for train idioms).
{idioms} idioms carry at least one pair.

Sources and licences (per-row `origin`, `attribution`, `license` fields in the full files):
- English Wiktionary via kaikki.org: idioms, meanings, example sentences with translations. CC BY-SA 4.0 / GFDL.
- Tatoeba: German sentences with human English translations, matched to idioms by a heuristic. CC BY 2.0 FR
  (https://tatoeba.org); sentence ids are kept in `attribution`.
- Synthetic rows generated with an open-weights model (`generated_with`), checked by an LLM and by hand.

This dataset is released under CC BY-SA 4.0. No data from idiom_s2t or Idioms-InContext-MT (CC BY-NC 4.0) is included;
idioms and sentences overlapping the idiom_s2t evaluation set were removed. Known issues: the idiom matcher can pick
literal uses; Wiktionary glosses are not verified idiomatic equivalents. Built for the Halo Competition.
"""


# --- stage: spotcheck ---


def stage_spotcheck(args) -> None:
    out = Path(args.out)
    kept = {r["id"] for n in ("sft_train", "grpo_train", "dev", "test_unseen", "test_seen") for r in read_jsonl(out / f"{n}.jsonl")}
    items = [i for i in read_jsonl(out / "items.jsonl") if i["id"] in kept]
    rng = random.Random(args.seed)
    strata = collections.defaultdict(list)
    for it in items:
        strata[(it["source"], it.get("tier", 0))].append(it)
    pick, per = [], -(-args.n // len(strata))
    for key, rows in sorted(strata.items()):
        pick += rng.sample(rows, min(per, len(rows)))
    pick = pick[: args.n]
    write_jsonl(out / "spotcheck.jsonl", pick)
    for k, it in enumerate(pick, 1):
        print(f"[{k}] {it['source']}/t{it.get('tier', '-')} | {it['idiom']} = {it['meaning_en'][:70]}\n    DE: {it['de']}\n    EN: {it['en']}")


def stage_offline(args) -> None:
    for fn in (stage_inventory, stage_contamination, stage_split, stage_tatoeba, stage_items, stage_build):
        fn(args)


STAGES = {"inventory": stage_inventory, "contamination": stage_contamination, "split": stage_split,
          "tatoeba": stage_tatoeba, "enrich": stage_enrich, "verify_equiv": stage_verify_equiv, "generate": stage_generate, "items": stage_items,
          "check": stage_check, "build": stage_build, "spotcheck": stage_spotcheck, "offline": stage_offline}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--tatoeba-cap", type=int, default=6, help="max Tatoeba sentences per idiom")
    ap.add_argument("--model", default="", help="OpenAI-compatible model id (default: deepseek-v4.1-flash to generate, claude-haiku-5.5 to check, on OpenRouter; gpt-6-luna on OpenAI)")
    ap.add_argument("--per-idiom", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fresh", action="store_true", help="generate new items for the test idioms")
    ap.add_argument("--dev", action="store_true", help="generate items for the dev idioms")
    ap.add_argument("--include-tier2", action="store_true", help="keep Tatoeba matches with no figurative-sense signal")
    ap.add_argument("--require-checked", action="store_true", help="keep only items that passed `check`")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
