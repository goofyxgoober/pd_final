"""Deterministic anti-hallucination checks applied to every LLM extraction."""
import re

from patchdiff.extraction.schema import CHANGE_TYPES

# Allow attached units (15%, 10s, 5m/s) or space-separated % / common units without swallowing words like "and" or "for".
_UNIT = r"(?i:ms|sec|secs|seconds?|min|mins|minutes?|hp|dmg|pts)\b"
_NUM = rf"[-+]?\d[\d.,]*(?:\s?%|\s+{_UNIT}|[%a-zA-Z/]+)?"
FROM_TO = re.compile(rf"from\s+(?P<old>{_NUM})\s+to\s+(?P<new>{_NUM})", re.IGNORECASE)
ARROW = re.compile(rf"(?P<old>{_NUM})\s*(?:->|→|=>)\s*(?P<new>{_NUM})")
# An item that still looks like a list means the model failed to split it.
LIST_ITEM = re.compile(r",|\band\b|&", re.IGNORECASE)


def canon(item):
    return re.sub(r"[^a-z0-9]", "", (item or "").lower())


def _squash(s):
    return re.sub(r"\s+", "", (s or "").lower())


def _in_text(needle, text):
    n = _squash(needle).rstrip(".,")
    return bool(n) and n in _squash(text)


_STRIP_RE = re.compile(r"[\"'`-]")
_TOK_RE = re.compile(r"[^\W_]+")


def _norm_tokens(s):
    s = (s or "").lower().replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = _STRIP_RE.sub("", s)
    return {
        t[:-1] if len(t) > 2 and t.endswith("s") and not t.endswith("ss") else t
        for t in _TOK_RE.findall(s)
    }


def _item_in_text(item, text):
    if _in_text(item, text):
        return True
    itoks = _norm_tokens(item)
    return bool(itoks) and itoks <= _norm_tokens(text)


def _pick(rx, text, item):
    """Choose the regex match that belongs to `item`.

    One match: it applies to every item in the bullet. Several matches (per-item
    values): take the first one starting at or after the item's position; if the
    item can't be located, return None and let the in-text checks decide.
    """
    ms = list(rx.finditer(text))
    if len(ms) <= 1:
        return ms[0] if ms else None
    pos = text.lower().find(item.lower()) if item else -1
    if pos < 0:
        return None
    return next((m for m in ms if m.start() >= pos), None)


def validate(text, out):
    """Returns (fields, flags). fields: item, stat, change_type, old_value, new_value, validated."""
    item = (out.get("item") or "").strip()
    stat = (out.get("stat") or "").strip()
    ctype = (out.get("change_type") or "").strip()
    old = (out.get("old_value") or "").strip()
    new = (out.get("new_value") or "").strip()
    flags = []

    if item and not _item_in_text(item, text):
        flags.append("item_not_in_text")
    if item and LIST_ITEM.search(item):
        flags.append("item_looks_like_list")
    if ctype not in CHANGE_TYPES:
        flags.append("bad_change_type")
        ctype = "other"

    m = _pick(FROM_TO, text, item) or _pick(ARROW, text, item)
    if m:
        ro, rn = m.group("old").strip().rstrip(".,"), m.group("new").strip().rstrip(".,")
        if (old or new) and (_squash(old) != _squash(ro) or _squash(new) != _squash(rn)):
            flags.append("regex_override")
        old, new = ro, rn
    else:
        if old and not _in_text(old, text):
            flags.append("old_value_not_in_text")
        if new and not _in_text(new, text):
            flags.append("new_value_not_in_text")

    validated = int(not any(f not in ("regex_override", "item_looks_like_list") for f in flags))
    return {"item": item, "stat": stat, "change_type": ctype,
            "old_value": old, "new_value": new, "validated": validated}, flags
