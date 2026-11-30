"""Rubric + prompt builder for the teacher LLM that labels segments (dev-time only)."""
SYSTEM = """You label segments of video game announcements.
A segment is 'change' if it states a concrete modification to the game: balance changes, bug fixes,
new/removed content, system or UI changes, performance changes.
A segment is 'non_change' if it is anything else: section headers, intro/outro prose, thanks,
promotions, store/sale links, esports or event news, credits, social links, or vague marketing.
Judge each segment using its section and parent context. Return JSON only."""

SEGMENT_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"i": {"type": "integer"},
                       "label": {"type": "string", "enum": ["change", "non_change"]},
                       "confidence": {"type": "number"}},
        "required": ["i", "label", "confidence"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}


def build_post_prompt(title, segs, max_chars=300):
    lines = [f"[{i}] {s.context[:max_chars]}" for i, s in enumerate(segs)]
    head = f"Post title: {title}\n" if title else ""
    return (f"{head}Label every numbered segment. Output: "
            '{"labels":[{"i":0,"label":"change","confidence":0.9}, ...]}\n\n' + "\n".join(lines))
