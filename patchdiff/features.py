"""Game-agnostic structural features for a Segment. Order is fixed by FEATURE_NAMES."""
import math
import re

FROM_TO = re.compile(r"\bfrom\s+[-+]?\d[\d.,]*\S*\s+to\s+[-+]?\d[\d.,]*", re.IGNORECASE)
ARROW = re.compile(r"->|→|=>")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
PERCENT = re.compile(r"\d\s?%")
CHANGE_VERBS = re.compile(r"\b(increas|decreas|reduc|lower|rais|boost|nerf|buff|improv|adjust|tweak|rebalanc|extend|shorten|chang)\w*", re.IGNORECASE)
FIX_VERBS = re.compile(r"\b(fix|resolv|correct|address)\w*", re.IGNORECASE)
NEW_VERBS = re.compile(r"\b(add|new|introduc|implement|unlock|launch)\w*", re.IGNORECASE)
URL = re.compile(r"https?://|www\.", re.IGNORECASE)
PROMO = re.compile(r"\b(buy|sale|discount|stream|watch|tournament|giveaway|follow us|join us|thank|wishlist|subscribe|trailer|merch|ticket|vote)\w*", re.IGNORECASE)
SEC_CHANGE = re.compile(r"\b(balance|gameplay|changes?|fix(?:es|ed)?|bugs?|weapons?|heroes|items?|maps?|economy|general|improvements|updates?|misc|ui|audio|performance|crash\w*)\b", re.IGNORECASE)
SEC_NON = re.compile(r"\b(community|esports|major|tournament|store|market|merch|events?|stream|credits|thanks|about|faq|links|follow|social|giveaway|sale)\b", re.IGNORECASE)

FEATURE_NAMES = [
    "log_len", "n_words", "digit_frac", "n_numbers", "n_percent", "has_from_to", "has_arrow",
    "change_verbs", "fix_verbs", "new_verbs", "has_url", "promo_words", "depth", "position",
    "ends_period", "title_case_short", "section_change", "section_nonchange", "header_like", "has_parent",
]
FEATURE_INDEX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def featurize(seg):
    t = seg.text or ""
    words = t.split()
    nw = len(words)
    chars = max(len(t), 1)
    header_like = float(nw <= 6 and not re.search(r"[.!?]\s*$|\d", t))
    title_case_short = float(0 < nw <= 6 and all(w[:1].isupper() for w in words if w[:1].isalpha()))
    return [
        math.log1p(len(t)), float(nw), sum(c.isdigit() for c in t) / chars, float(len(NUMBER.findall(t))),
        float(len(PERCENT.findall(t))), float(bool(FROM_TO.search(t))), float(bool(ARROW.search(t))),
        float(len(CHANGE_VERBS.findall(t))), float(len(FIX_VERBS.findall(t))), float(len(NEW_VERBS.findall(t))),
        float(bool(URL.search(t))), float(len(PROMO.findall(t))), float(seg.depth), float(seg.position),
        float(t.rstrip().endswith(".")), title_case_short,
        float(bool(SEC_CHANGE.search(seg.section or ""))), float(bool(SEC_NON.search(seg.section or ""))),
        header_like, float(bool(seg.parent)),
    ]
