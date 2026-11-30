"""Deterministic anti-hallucination checks applied to every LLM extraction."""
import re

from patchdiff.extraction.schema import CHANGE_TYPES

_NUM = r"[-+]?\d[\d.,]*(?:\s?[%a-zA-Z/]+)?"
FROM_TO = re.compile(rf"from\s+(?P<old>{_NUM})\s+to\s+(?P<new>{_NUM})", re.IGNORECASE)
ARROW = re.compile(rf"(?P<old>{_NUM})\s*(?:->|→|=>)\s*(?P<new>{_NUM})")


def canon(item):
    return re.sub(r"[^a-z0-9]", "", (item or "").lower())


def _squash(s):
    return re.sub(r"\s+", "", (s or "").lower())


def _in_text(needle, text):
    n = _squash(needle).rstrip(".,")
    return bool(n) and n in _squash(text)


def validate(text, out):
    """Returns (fields, flags). fields: item, stat, change_type, old_value, new_value, validated."""
    item = (out.get("item") or "").strip()
    stat = (out.get("stat") or "").strip()
    ctype = (out.get("change_type") or "").strip()
    old = (out.get("old_value") or "").strip()
    new = (out.get("new_value") or "").strip()
    flags = []

    if item and not _in_text(item, text):
        flags.append("item_not_in_text")
    if ctype not in CHANGE_TYPES:
        flags.append("bad_change_type")
        ctype = "other"

    m = FROM_TO.search(text) or ARROW.search(text)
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

    validated = int(not any(f != "regex_override" for f in flags))
    return {"item": item, "stat": stat, "change_type": ctype,
            "old_value": old, "new_value": new, "validated": validated}, flags
