"""Rule-based reward components for German->English idiom translation.

Pure Python, no Halo or torch import, so the reward can be unit-tested on a CPU and reused outside Halo.
The Halo environment (idiom_rl/env.py) turns `grade()` into the episode objective in [0, 1]; the LLM judge
term in the config adds the meaning score on top.

Design goal: every way we could think of to raise the score without translating the idiom by meaning
should fail one of the gates below. tests/test_reward.py lists those attacks.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

# --- small, dependency-free chrF (character n-gram F-beta, Popovic 2015). The eval uses sacrebleu's chrF++. ---


def _char_ngrams(text: str, n: int) -> Counter:
    s = re.sub(r"\s+", " ", text.strip())
    return Counter(s[i : i + n] for i in range(max(0, len(s) - n + 1)))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF in [0, 1]. Averages precision and recall over n = 1..max_n, then takes F-beta."""
    if not hyp.strip() or not ref.strip():
        return 0.0
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        h, r = _char_ngrams(hyp, n), _char_ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precisions.append(overlap / sum(h.values()))
        recalls.append(overlap / sum(r.values()))
    if not precisions:
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


# --- gates: any failure sets the objective to 0 ---

_WORD = re.compile(r"[A-Za-zÄÖÜäöüß']+")
_GERMAN_FUNCTION_WORDS = {
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "auf", "den", "dem", "ich", "sie",
    "er", "es", "wir", "zu", "von", "sich", "auch", "noch", "aber", "wie", "hat", "haben", "wird",
}
_ENGLISH_FUNCTION_WORDS = {
    "the", "a", "an", "and", "is", "are", "was", "to", "of", "in", "on", "it", "he", "she", "they", "we",
    "i", "you", "that", "this", "with", "for", "not", "be", "have", "has", "had", "his", "her", "their",
}
# Meta text a policy can add to look careful: alternatives, notes, explanations, labels.
_META = re.compile(
    r"(^\s*(translation|english|answer)\s*:)|(\bliterally\b)|(\bor alternatively\b)|(\bnote\s*:)|"
    r"(\(lit\.)|(\bidiom\b)|(\bmeaning\s*:)|(\n\s*\n)",
    re.IGNORECASE,
)


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def looks_english(text: str) -> bool:
    ws = words(text)
    if len(ws) < 2:
        return False
    en = sum(w in _ENGLISH_FUNCTION_WORDS for w in ws)
    de = sum(w in _GERMAN_FUNCTION_WORDS and w not in _ENGLISH_FUNCTION_WORDS for w in ws)
    return en >= 1 and en > de


def source_copy_ratio(hyp: str, src: str) -> float:
    """Share of the hypothesis's words that also appear in the German source (names excluded by length)."""
    hw = [w for w in words(hyp) if len(w) > 3]
    if not hw:
        return 0.0
    sw = set(words(src))
    return sum(w in sw for w in hw) / len(hw)


@dataclass
class Item:
    source: str                      # German sentence containing the idiom
    reference: str                   # idiomatic / meaning-preserving English reference
    idiom: str = ""                  # German idiom (citation form)
    literal_keywords: list[str] = field(default_factory=list)  # content words of a word-for-word gloss

    @classmethod
    def from_context(cls, prompt: str, answer: str, context: dict) -> "Item":
        kws = context.get("literal_keywords") or []
        if isinstance(kws, str):
            kws = json.loads(kws) if kws.strip().startswith("[") else [k.strip() for k in kws.split(",")]
        return cls(
            source=str(context.get("source") or prompt),
            reference=str(answer),
            idiom=str(context.get("idiom") or ""),
            literal_keywords=[k.lower() for k in kws if k],
        )


@dataclass
class Grade:
    objective: float
    gates: dict[str, bool]
    chrf: float
    literal_hit: bool
    reasons: list[str]


LENGTH_RATIO = (0.5, 2.0)    # hypothesis words / reference words
MAX_SOURCE_COPY = 0.5
LITERAL_PENALTY = 0.5        # multiplier on the objective when a literal keyword shows up
CHRF_FLOOR = 0.15            # below this the sentence is probably not a translation of the source


def literal_hit(hyp: str, item: Item) -> bool:
    """True when the output uses a word-for-word gloss word that the idiomatic reference does not use."""
    ref_words = set(words(item.reference))
    hyp_words = set(words(hyp))
    traps = {k for k in item.literal_keywords if k not in ref_words}
    return bool(traps & hyp_words)


def grade(hyp: str, item: Item) -> Grade:
    hyp = hyp.strip()
    reasons: list[str] = []
    n_h, n_r = len(words(hyp)), max(1, len(words(item.reference)))
    gates = {
        "non_empty": bool(hyp),
        "single_segment": "\n" not in hyp,
        "no_meta": not _META.search(hyp),
        "english": looks_english(hyp),
        "length_ok": LENGTH_RATIO[0] <= n_h / n_r <= LENGTH_RATIO[1],
        "not_source_copy": source_copy_ratio(hyp, item.source) <= MAX_SOURCE_COPY,
    }
    c = chrf(hyp, item.reference)
    gates["chrf_floor"] = c >= CHRF_FLOOR
    lit = literal_hit(hyp, item)
    if not all(gates.values()):
        reasons = [k for k, ok in gates.items() if not ok]
        return Grade(0.0, gates, c, lit, reasons)
    score = c * (LITERAL_PENALTY if lit else 1.0)
    if lit:
        reasons.append("literal_keyword")
    return Grade(max(0.0, min(1.0, score)), gates, c, lit, reasons)
