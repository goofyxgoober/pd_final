"""DB-free tests for multi-item extraction, validation, and prompt rules."""
import unittest
from contextlib import nullcontext

from patchdiff.extraction.extractor import (
    CHILD_SQL,
    UPDATE_SQL,
    _outputs,
    child_id,
    extract_pending,
)
from patchdiff.extraction.schema import FEW_SHOT, SYSTEM
from patchdiff.extraction.validators import validate


def rec(idx, item, stat="recoil", ct="buff", old="", new=""):
    return {"idx": idx, "item": item, "stat": stat, "change_type": ct, "old_value": old, "new_value": new}


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows
        self.calls = []

    def execute(self, sql, args=()):
        self.calls.append((sql, args))
        if sql.lstrip().upper().startswith("SELECT"):
            class _Res:
                def __init__(self, r):
                    self._r = r

                def fetchall(self):
                    return self._r

            return _Res(self._rows)
        return None

    def transaction(self):
        return nullcontext()


class _FakeLLM:
    def __init__(self, response):
        self._response = response

    def json_chat(self, *args, **kwargs):
        return self._response


class MultiItemTest(unittest.TestCase):
    def test_outputs_keeps_all_records_per_idx(self):
        res = {"records": [rec(0, "ARX"), rec(0, "C8"), rec(1, "AUG")]}
        out = _outputs(res)
        self.assertEqual([r["item"] for r in out[0]], ["ARX", "C8"])
        self.assertEqual(len(out[1]), 1)

    def test_outputs_skips_bad_entries(self):
        out = _outputs({"records": [rec(0, "ARX"), "junk", {"item": "x"}, {"idx": "z"}]})
        self.assertEqual(list(out), [0])

    def test_single_item_unchanged(self):
        f, flags = validate("AUG: Reduced recoil from 12 to 10", rec(0, "AUG", old="12", new="10"))
        self.assertEqual((f["old_value"], f["new_value"], f["validated"]), ("12", "10", 1))
        self.assertNotIn("item_looks_like_list", flags)

    def test_shock_and_awe_keeps_flag_and_stays_validated(self):
        text = "Shock and Awe: Now stuns instead of slows targets."
        f, flags = validate(text, rec(0, "Shock and Awe", stat="", ct="buff"))
        self.assertIn("item_looks_like_list", flags)
        self.assertEqual(f["validated"], 1)

    def test_slash_item_not_flagged_as_list(self):
        text = "M4/M16 damage increased from 25 to 27"
        f, flags = validate(text, rec(0, "M4/M16", stat="damage", ct="buff", old="25", new="27"))
        self.assertNotIn("item_looks_like_list", flags)
        self.assertEqual(f["validated"], 1)

    def test_hp_unit_kept_attached(self):
        text = "Armor reduced from 100 HP to 90 HP"
        f, flags = validate(text, rec(0, "Armor", stat="armor", ct="nerf", old="100 HP", new="90 HP"))
        self.assertEqual((f["old_value"], f["new_value"], f["validated"]), ("100 HP", "90 HP", 1))
        self.assertEqual(flags, [])

    def test_split_items_validate(self):
        text = "Improved recoil for: ARX, C8, M1014, and TCSG12"
        for it in ("ARX", "C8", "M1014", "TCSG12"):
            f, flags = validate(text, rec(0, it))
            self.assertEqual(f["validated"], 1, (it, flags))

    def test_hallucinated_item_flagged(self):
        _, flags = validate("Improved recoil for: ARX, C8", rec(0, "AK47"))
        self.assertIn("item_not_in_text", flags)

    def test_token_matching_shared_modifier_curly_quotes_and_plurals(self):
        f1, fl1 = validate("Kestrel and Cobalt scopes adjusted", rec(0, "Kestrel scope"))
        self.assertEqual((f1["validated"], fl1), (1, []))

        f2, fl2 = validate("Fixed \u201cCobalt\u201d and Kestrel\u2019s scopes", rec(0, "Kestrel's scope"))
        self.assertEqual((f2["validated"], fl2), (1, []))
        f3, fl3 = validate("Fixed \u201cCobalt\u201d and Kestrel\u2019s scopes", rec(0, "Cobalt"))
        self.assertEqual((f3["validated"], fl3), (1, []))

        f4, fl4 = validate("Cobalt scopes reduced from 12 to 10", rec(0, "Cobalt scope", old="12", new="10"))
        self.assertEqual((f4["validated"], fl4), (1, []))

        f5, fl5 = validate("Kestrel and Cobalt scopes adjusted", rec(0, "Zortan map"))
        self.assertIn("item_not_in_text", fl5)
        self.assertEqual(f5["validated"], 0)

    def test_extract_keeps_shared_modifier_items_under_token_matching(self):
        conn = _FakeConn([{"record_id": "r3", "full_text": "Kestrel and Cobalt scopes fixed", "text": "Kestrel and Cobalt scopes fixed"}])
        llm = _FakeLLM({"records": [
            rec(0, "Kestrel scope", stat="", ct="bug_fix"),
            rec(0, "Cobalt scope", stat="", ct="bug_fix"),
            rec(0, "Zortan map", stat="", ct="bug_fix"),
        ]})
        with self.assertLogs("patchdiff.extraction.extractor", level="INFO") as cm:
            extract_pending(conn, llm, batch_size=8)
        updates = [args for sql, args in conn.calls if sql == UPDATE_SQL]
        inserts = [args for sql, args in conn.calls if sql == CHILD_SQL]
        self.assertEqual(updates[0][0], "Kestrel scope")
        self.assertEqual(len(inserts), 1)
        self.assertEqual(inserts[0][3], "Cobalt scope")
        self.assertTrue(any("1 item_not_in_text item(s) dropped" in msg for msg in cm.output))

    def test_per_item_values_not_overwritten(self):
        text = "AK damage from 30 to 28 and M4 damage from 25 to 24"
        ak, _ = validate(text, rec(0, "AK", "damage", "nerf", "30", "28"))
        m4, _ = validate(text, rec(0, "M4", "damage", "nerf", "25", "24"))
        self.assertEqual((ak["old_value"], ak["new_value"]), ("30", "28"))
        self.assertEqual((m4["old_value"], m4["new_value"]), ("25", "24"))

    def test_shared_values_apply_to_all_items(self):
        text = "Reduced recoil from 12 to 10 for ARX and C8"
        for it in ("ARX", "C8"):
            f, _ = validate(text, rec(0, it))
            self.assertEqual((f["old_value"], f["new_value"]), ("12", "10"))

    def test_child_id_deterministic_and_distinct(self):
        a = {"item": "C8", "stat": "recoil", "old_value": "", "new_value": ""}
        b = {"item": "ARX", "stat": "recoil", "old_value": "", "new_value": ""}
        self.assertEqual(child_id("p1", a), child_id("p1", a))
        self.assertNotEqual(child_id("p1", a), child_id("p1", b))
        self.assertNotEqual(child_id("p1", a), child_id("p2", a))

    def test_extract_drops_item_not_in_text_when_valid_exists(self):
        conn = _FakeConn([{"record_id": "r1", "full_text": "Red Dot and ACOG sights fixed", "text": "Red Dot and ACOG sights fixed"}])
        llm = _FakeLLM({"records": [
            rec(0, "ACOG sights", stat="", ct="bug_fix"),
            rec(0, "Kanal map", stat="", ct="bug_fix"),
        ]})
        with self.assertLogs("patchdiff.extraction.extractor", level="INFO") as cm:
            extract_pending(conn, llm, batch_size=8)
        updates = [args for sql, args in conn.calls if sql == UPDATE_SQL]
        inserts = [args for sql, args in conn.calls if sql == CHILD_SQL]
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0][0], "ACOG sights")
        self.assertEqual(inserts, [])
        self.assertTrue(any("1 item_not_in_text item(s) dropped" in msg for msg in cm.output))

    def test_extract_keeps_only_first_when_all_items_not_in_text(self):
        conn = _FakeConn([{"record_id": "r2", "full_text": "Updated lobby layout", "text": "Updated lobby layout"}])
        llm = _FakeLLM({"records": [
            rec(0, "Alpha", stat="", ct="other"),
            rec(0, "Beta", stat="", ct="other"),
        ]})
        with self.assertLogs("patchdiff.extraction.extractor", level="INFO") as cm:
            extract_pending(conn, llm, batch_size=8)
        updates = [args for sql, args in conn.calls if sql == UPDATE_SQL]
        inserts = [args for sql, args in conn.calls if sql == CHILD_SQL]
        self.assertEqual(len(updates), 1)
        self.assertEqual(updates[0][0], "Alpha")
        self.assertIn("item_not_in_text", updates[0][7])
        self.assertFalse(updates[0][6])
        self.assertEqual(inserts, [])
        self.assertTrue(any("1 item_not_in_text item(s) dropped" in msg for msg in cm.output))

    def test_schema_prompt_rules_and_invented_examples(self):
        self.assertIn("never shorten or rephrase", SYSTEM)
        self.assertIn("proper name", SYSTEM)
        self.assertIn("idx MUST be the number", SYSTEM)
        self.assertIn("Rock and Roll", SYSTEM)
        self.assertIn("Rock and Roll", FEW_SHOT)
        for db_name in ("ARX", "C8", "M1014", "TCSG12"):
            self.assertNotIn(db_name, SYSTEM)
            self.assertNotIn(db_name, FEW_SHOT)


if __name__ == "__main__":
    unittest.main()
