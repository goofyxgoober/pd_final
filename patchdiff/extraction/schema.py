"""JSON schema + prompts for per-bullet structured extraction."""
CHANGE_TYPES = ["buff", "nerf", "bug_fix", "new_content", "other"]

# Schema is unchanged: a bullet that lists several items is returned as several
# records sharing the same idx.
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
For EACH numbered bullet return one record PER ITEM changed:
- idx: each record's idx MUST be the number [N] of the bullet the item appears in. Never skip a bullet or shift idx.
- item: ONE weapon/hero/ability/map/system. Copy item names exactly as written and never shorten or rephrase them (use the parent context if the bullet omits it).
  If "and" or a comma is part of a proper name (facet, encounter, map, mode, feature, e.g. "Rock and Roll"), keep it as one item.
  Split only when "and" or a comma separates distinct weapons, heroes, or abilities (e.g. "Improved recoil for: Cobalt-7, Viper-X, and Bramble-9").
  Never put several distinct items in one item field.
- stat: the attribute changed (e.g. damage, cooldown, recoil, price). Empty string if none.
- change_type: buff (makes it stronger), nerf (weaker), bug_fix, new_content, or other.
  Judge direction by effect on the player: lower recoil or cooldown is a buff, lower damage or higher spread is a nerf.
- old_value / new_value: copy numbers (with units if attached) exactly as written, using the values that belong to that item.
  Empty string if not stated.
Never invent values that are not in the bullet. Return JSON only."""

FEW_SHOT = """Example input:
[0] Weapons > Kestrel-4: Reduced recoil from 12 to 10
[1] Fixed a crash when opening the shop
[2] Improved recoil for: Cobalt-7, Viper-X, and Bramble-9
[3] Rock and Roll: Cooldown reduced from 14s to 12s
[4] Ironclad damage from 30 to 28 and Sparkfin damage from 25 to 24
Example output:
{"records":[{"idx":0,"item":"Kestrel-4","stat":"recoil","change_type":"buff","old_value":"12","new_value":"10"},
{"idx":1,"item":"shop","stat":"","change_type":"bug_fix","old_value":"","new_value":""},
{"idx":2,"item":"Cobalt-7","stat":"recoil","change_type":"buff","old_value":"","new_value":""},
{"idx":2,"item":"Viper-X","stat":"recoil","change_type":"buff","old_value":"","new_value":""},
{"idx":2,"item":"Bramble-9","stat":"recoil","change_type":"buff","old_value":"","new_value":""},
{"idx":3,"item":"Rock and Roll","stat":"cooldown","change_type":"buff","old_value":"14s","new_value":"12s"},
{"idx":4,"item":"Ironclad","stat":"damage","change_type":"nerf","old_value":"30","new_value":"28"},
{"idx":4,"item":"Sparkfin","stat":"damage","change_type":"nerf","old_value":"25","new_value":"24"}]}"""


def build_prompt(texts):
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(texts))
    return f"{FEW_SHOT}\n\nNow extract:\n{body}"
