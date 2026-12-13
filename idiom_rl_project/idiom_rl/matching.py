"""Find German idioms inside German sentences (no external NLP libs).

An idiom matches a sentence when every *anchor* (non-function word) of the idiom has a stem match among the
sentence's tokens, inside a window. Verbs move around in German, so order is ignored; separable-prefix verbs
("zudrücken" -> "drückte ... zu") are handled. This is a precision-first heuristic: it misses strong-verb forms
("zog") and plural umlauts. The spot-check in PLAN/DATA_REPORT measures how often a match is wrong.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TOKEN = re.compile(r"[A-Za-zÄÖÜäöüß]+(?:-[A-Za-zÄÖÜäöüß]+)*")

PLACEHOLDERS = {
    "jemanden", "jemandem", "jemandes", "jemand", "jmdn", "jmdm", "jmds", "jmd", "etwas", "etw", "sich", "mich",
    "dich", "ihn", "uns", "euch", "ihm", "ihr", "ihnen", "jdm", "jdn", "jds", "irgendwo", "irgendwie", "irgendwas",
}
FUNCTION = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer", "eines", "und", "oder",
    "in", "im", "ins", "an", "am", "auf", "aus", "bei", "mit", "nach", "von", "vom", "zu", "zum", "zur", "über",
    "unter", "vor", "hinter", "für", "um", "durch", "gegen", "ohne", "bis", "wie", "als", "so", "nicht", "kein",
    "keine", "keinen", "keinem", "keiner", "es", "man", "sein", "seine", "seinen", "seinem", "seiner", "ihre",
    "ihren", "haben", "werden", "können", "müssen", "sollen", "wollen", "dürfen", "lassen", "machen", "gehen",
    "kommen", "geben", "nehmen", "halten", "bleiben", "stehen", "liegen", "zwischen", "neben", "auch", "noch",
    "schon", "nur", "mal", "nichts", "viel", "viele", "mehr", "sehr", "gut", "ganz", "wohl", "eben", "ja", "da", "dann", "wenn", "dass", "zum", "beim", "hin", "her", "all", "alle", "alles",
}
SEP_PREFIXES = (
    "zurück", "zusammen", "vorbei", "voran", "heraus", "hinaus", "herein", "hinein", "herum", "weiter", "vorweg",
    "empor", "entgegen", "fest", "frei", "los", "weg", "ab", "an", "auf", "aus", "bei", "ein", "her", "hin", "mit",
    "nach", "vor", "zu", "um", "durch", "über", "unter", "dar", "fort", "hoch", "nieder", "statt", "teil",
)


def tokens(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


MAX_SUFFIX = 3  # a token may extend its anchor's stem by at most this many letters (zieh -> zieht, ziehst)


def stem(tok: str) -> str:
    """Strip one German inflection ending (-en, -e, -n) when 4+ letters remain; otherwise keep the word."""
    for suf in ("en", "e", "n"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def stem_hit(st: str, tok: str) -> bool:
    return tok.startswith(st) and len(tok) - len(st) <= MAX_SUFFIX


LIGHT_VERBS = {  # lemma -> stems of the forms we accept (irregular verbs need their own)
    "kommen": ("komm", "kam", "käm"), "gehen": ("geh", "ging", "gang"), "geben": ("geb", "gib", "gab", "gäb"),
    "nehmen": ("nehm", "nimm", "nahm", "nähm"), "halten": ("halt", "hält", "hielt"), "machen": ("mach",),
    "lassen": ("lass", "läss", "ließ", "lies"), "stehen": ("steh", "stand", "stünd"), "liegen": ("lieg", "lag"),
    "bleiben": ("bleib", "blieb"),
}
PREP_FORMS = {
    "zur": {"zur", "zu"}, "zum": {"zum", "zu"}, "zu": {"zu", "zur", "zum"}, "im": {"im", "in"}, "ins": {"ins", "in"},
    "in": {"in", "im", "ins"}, "am": {"am", "an"}, "an": {"an", "am", "ans"}, "beim": {"beim", "bei"},
    "bei": {"bei", "beim"}, "vom": {"vom", "von"}, "von": {"von", "vom"}, "auf": {"auf", "aufs"},
    "aus": {"aus"}, "mit": {"mit"}, "nach": {"nach"}, "über": {"über", "übers"}, "unter": {"unter"},
    "vor": {"vor"}, "hinter": {"hinter"}, "für": {"für"}, "um": {"um"}, "durch": {"durch"}, "gegen": {"gegen"},
    "ohne": {"ohne"},
}


@dataclass(frozen=True)
class IdiomKey:
    anchors: tuple[str, ...]      # lowercase anchor tokens of the idiom
    n_tokens: int                 # tokens of the citation form (placeholders removed)
    light: tuple[str, ...] = ()   # light verbs of the idiom (kommen, halten, ...): required, but not anchors
    preps: tuple[str, ...] = ()   # prepositions of the idiom: required, contractions accepted

    @property
    def stems(self) -> tuple[str, ...]:
        return tuple(stem(a) for a in self.anchors)

    @property
    def valid(self) -> bool:
        """Enough signal to match on: 2+ anchors, or 1 long anchor in a 3+ token idiom."""
        return len(self.anchors) >= 2 or (len(self.anchors) == 1 and len(self.anchors[0]) >= 7 and self.n_tokens >= 3)


def idiom_key(idiom: str) -> IdiomKey:
    cleaned = re.sub(r"\([^)]*\)", " ", idiom)
    toks = []
    for raw in cleaned.split():
        if "/" in raw:
            continue
        toks += tokens(raw)
    toks = [t for t in toks if t not in PLACEHOLDERS]
    anchors = tuple(t for t in toks if t not in FUNCTION and len(t) >= 3)
    light = tuple(t for t in toks if t in LIGHT_VERBS)
    preps = tuple(t for t in toks if t in PREP_FORMS)
    return IdiomKey(anchors=anchors, n_tokens=len(toks), light=light, preps=preps)


def _match_anchor(anchor: str, sent: list[str], used: set[int]) -> int | None:
    st = stem(anchor)
    for i, tok in enumerate(sent):
        if i not in used and stem_hit(st, tok):
            return i
    for p in SEP_PREFIXES:                       # separable verb: prefix is its own token
        if anchor.startswith(p) and len(anchor) - len(p) >= 4:
            rest = stem(anchor[len(p):])
            pi = next((i for i, t in enumerate(sent) if t == p and i not in used), None)
            ri = next((i for i, t in enumerate(sent) if stem_hit(rest, t) and i not in used), None)
            if pi is not None and ri is not None:
                return ri
    return None


def match(key: IdiomKey, sent_tokens: list[str], window_extra: int = 6) -> bool:
    if not key.valid:
        return False
    sent_set = set(sent_tokens)
    for prep in key.preps:
        if not (PREP_FORMS[prep] & sent_set):
            return False
    for verb in key.light:
        if not any(t.startswith(f) and len(t) - len(f) <= MAX_SUFFIX for f in LIGHT_VERBS[verb] for t in sent_tokens):
            return False
    used: set[int] = set()
    pos = []
    for a in key.anchors:
        i = _match_anchor(a, sent_tokens, used)
        if i is None:
            return False
        used.add(i)
        pos.append(i)
    return max(pos) - min(pos) <= key.n_tokens + window_extra
