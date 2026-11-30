"""JSON schema + prompts for per-bullet structured extraction."""
CHANGE_TYPES = ["buff", "nerf", "bug_fix", "new_content", "other"]

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {"records": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "idx": {"type": "integer"},
            "item": {"type": "string"},
            "stat": {"type": "string"},
            "change_type": {"type": "string", "enum": CHANGE_TYPES},
            "old_value": {"type": "string"},
            "new_value": {"type": "string"},
        },
        "required": ["idx", "item", "stat", "change_type", "old_value", "new_value"],
        "additionalProperties": False}}},
    "required": ["records"], "additionalProperties": False,
}

SYSTEM = """You extract structured game changes from patch-note bullets.
For EACH numbered bullet return one record:
- item: the weapon/hero/ability/map/system being changed, copied exactly as written (use the parent context if the bullet omits it).
- stat: the attribute changed (e.g. damage, cooldown, recoil, price). Empty string if none.
- change_type: buff (makes it stronger), nerf (weaker), bug_fix, new_content, or other.
- old_value / new_value: copy numbers exactly as written. Empty string if not stated.
Never invent values that are not in the bullet. Return JSON only."""

FEW_SHOT = """Example input:
[0] Weapons > AUG: Reduced recoil from 12 to 10
[1] Fixed a crash when opening the shop
Example output:
{"records":[{"idx":0,"item":"AUG","stat":"recoil","change_type":"buff","old_value":"12","new_value":"10"},
{"idx":1,"item":"shop","stat":"","change_type":"bug_fix","old_value":"","new_value":""}]}"""


def build_prompt(texts):
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
    return f"{FEW_SHOT}\n\nNow extract:\n{body}"
