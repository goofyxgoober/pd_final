"""Tests for Vercel serverless search handler (api/search.py, api/stats.py, api/timeline.py) HTTP contract and headers."""
import json
import os
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch

from api.record import handler as record_handler
from api.search import _search_lock
from api.search import handler as search_handler
from api.stats import handler as stats_handler
from api.timeline import handler as timeline_handler
from patchdiff import config  # noqa: F401  # loads .env into os.environ

MOCK_RESULTS = [
    {
        "record_id": "b3f5f93df273ab1f",
        "game": "counter-strike-2",
        "appid": "730",
        "date": "2024-02-06",
        "version": "1.39.8.7",
        "post_title": "Release Notes for 2/6/2024",
        "section": "Gameplay",
        "parent": "AUG",
        "text": "Reduced recoil from 12 to 10",
        "item": "AUG",
        "item_canon": "aug",
        "stat": "recoil",
        "change_type": "nerf",
        "old_value": "12",
        "new_value": "10",
        "validated": True,
        "flags": "",
        "extracted": True,
        "url": "https://store.steampowered.com/news/app/730/view/123",
        "score": 0.03279,
    },
    {
        "record_id": "c4f5f93df273ab2e",
        "game": "counter-strike-2",
        "appid": "730",
        "date": "2024-02-06",
        "version": "1.39.8.7",
        "post_title": "Release Notes for 2/6/2024",
        "section": "Gameplay",
        "parent": "SG 553",
        "text": "Adjusted recoil pattern",
        "item": "SG 553",
        "item_canon": "sg553",
        "stat": "recoil",
        "change_type": "nerf",
        "old_value": "15",
        "new_value": "14",
        "validated": True,
        "flags": "",
        "extracted": True,
        "url": "https://store.steampowered.com/news/app/730/view/124",
        "score": 0.02511,
    },
    {
        "record_id": "d5f5f93df273ab3f",
        "game": "dota-2",
        "appid": "570",
        "date": "2024-02-06",
        "version": "7.35b",
        "post_title": "Dota 2 Update - 7.35b",
        "section": "Items",
        "parent": "Maelstrom",
        "text": "Chain lightning damage reduced",
        "item": "Maelstrom",
        "item_canon": "maelstrom",
        "stat": "damage",
        "change_type": "nerf",
        "old_value": "140",
        "new_value": "120",
        "validated": True,
        "flags": "",
        "extracted": True,
        "url": "https://store.steampowered.com/news/app/570/view/125",
        "score": 0.01945,
    },
]


def _check_db_available() -> bool:
    """Check if DATABASE_URL is configured, reachable, and seeded with records."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        return False
    try:
        import psycopg

        with psycopg.connect(db_url, timeout=2) as conn:
            row = conn.execute("SELECT count(*) as cnt FROM records").fetchone()
            count = row[0] if isinstance(row, (tuple, list)) else row.get("cnt", 0)
            return count > 0
    except Exception:  # noqa: BLE001
        return False


_DB_READY = _check_db_available()


class MockSocket:
    """Mock socket implementing the minimal interface required by BaseHTTPRequestHandler."""

    def __init__(self, raw_http: bytes):
        self.rfile = BytesIO(raw_http)
        self.wfile = BytesIO()

    def makefile(self, mode: str, *args, **kwargs):
        if "r" in mode:
            return self.rfile
        return self.wfile

    def sendall(self, data: bytes):
        self.wfile.write(data)


class MockHttpResponse:
    """Parsed HTTP response from MockSocket."""

    def __init__(self, raw_bytes: bytes):
        parts = raw_bytes.split(b"\r\n\r\n", 1)
        header_part = parts[0].decode("iso-8859-1")
        self.body_bytes = parts[1] if len(parts) > 1 else b""
        self.body = self.body_bytes.decode("utf-8")

        lines = header_part.split("\r\n")
        status_line = lines[0] if lines else ""
        status_tokens = status_line.split(" ", 2)
        self.status_code = int(status_tokens[1]) if len(status_tokens) > 1 else 0

        self.headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                self.headers[k.strip()] = v.strip()

    def json(self):
        return json.loads(self.body)


def make_request(path: str, handler_cls=search_handler) -> MockHttpResponse:
    """Execute request through Vercel handler BaseHTTPRequestHandler entrypoint."""
    raw_http = f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
    sock = MockSocket(raw_http)
    handler_cls(sock, ("127.0.0.1", 80), None)
    return MockHttpResponse(sock.wfile.getvalue())


def _mock_search(params, conn, state):
    """Fallback search implementation for unit tests when live database is offline."""
    from patchdiff.preprocess import tokenize
    from patchdiff.search.service import EXPANSIONS, validate_params

    v = validate_params(params)
    q = v["q"]
    mode = v["mode"]
    k = v["k"]

    records = list(MOCK_RESULTS)
    game = v.get("game")
    ctype = v.get("type")
    from_date = v.get("from")
    to_date = v.get("to")

    filtered = []
    for r in records:
        if game and r.get("game") != game and r.get("appid") != game:
            continue
        if ctype and r.get("change_type") != ctype:
            continue
        if from_date and r.get("date", "") < from_date:
            continue
        if to_date and r.get("date", "") > to_date:
            continue
        filtered.append(r)

    sliced = filtered[:k]
    state.last_latencies = {
        "embed": 0.001,
        "bm25": 0.001,
        "dense": 0.001,
        "fusion": 0.001,
        "total": 0.004,
        "dense_fallback": False,
    }

    terms = tokenize(q)
    expanded_words = [s for w in q.lower().split() for s in EXPANSIONS.get(w, [])]
    seen_exp = set()
    query_words = set(q.lower().split())
    expanded_to = [w for w in expanded_words if w not in seen_exp and not seen_exp.add(w) and w not in query_words]

    return {
        "results": sliced,
        "total": len(sliced),
        "mode": mode,
        "query": q,
        "terms": terms,
        "expanded_to": expanded_to,
    }


class VercelHandlerTest(unittest.TestCase):
    def setUp(self):
        self._patches = []
        if not _DB_READY:
            mock_conn = MagicMock()
            mock_state = MagicMock()
            mock_state.last_latencies = {"embed": 0.001, "bm25": 0.001, "dense": 0.001, "fusion": 0.001, "total": 0.004}

            p1 = patch("api.search._get_connection", return_value=mock_conn)
            p2 = patch("api.search._get_search_state", return_value=mock_state)
            p3 = patch("patchdiff.search.service.search", side_effect=_mock_search)

            p1.start()
            p2.start()
            p3.start()
            self._patches.extend([p1, p2, p3])

    def tearDown(self):
        for p in self._patches:
            p.stop()

    def test_sample_query_success_contract(self):
        resp = make_request("/api/search?q=recoil&mode=hybrid&k=3")

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Content-Type"), "application/json")
        self.assertEqual(
            resp.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )

        body = resp.json()
        self.assertIn("results", body)
        self.assertIn("total", body)
        self.assertEqual(body["mode"], "hybrid")
        self.assertEqual(len(body["results"]), 3)
        self.assertEqual(body["total"], 3)

        # Additive top-level fields
        self.assertEqual(body["query"], "recoil")
        self.assertIn("terms", body)
        self.assertIn("expanded_to", body)

        expected_cols = (
            "record_id",
            "game",
            "date",
            "version",
            "section",
            "parent",
            "text",
            "item",
            "stat",
            "change_type",
            "old_value",
            "new_value",
            "validated",
            "flags",
            "url",
            "score",
            # Additive record-level fields
            "item_canon",
            "post_title",
            "extracted",
        )
        first = body["results"][0]
        for col in expected_cols:
            self.assertIn(col, first)

        self.assertEqual(first["record_id"], "b3f5f93df273ab1f")
        self.assertAlmostEqual(first["score"], 0.03279, places=4)
        self.assertEqual(first["item_canon"], "aug")
        self.assertEqual(first["post_title"], "Release Notes for 2/6/2024")
        self.assertTrue(first["extracted"])

    def test_missing_q_returns_400(self):
        resp = make_request("/api/search")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "q is required")

        resp2 = make_request("/api/search?mode=hybrid")
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)
        self.assertEqual(resp2.json().get("error"), "q is required")

        resp3 = make_request("/api/search?q=%20%20%20")
        self.assertEqual(resp3.status_code, 400)
        self.assertNotIn("Cache-Control", resp3.headers)
        self.assertEqual(resp3.json().get("error"), "q is required")

    def test_long_query_returns_400(self):
        long_q = "a" * 201
        resp = make_request(f"/api/search?q={long_q}")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "Query length must be at most 200 characters")

    def test_bad_mode_returns_400(self):
        resp = make_request("/api/search?q=recoil&mode=invalid_mode")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "mode must be hybrid, bm25 or dense")

    def test_bad_k_returns_400(self):
        resp = make_request("/api/search?q=recoil&k=not_an_integer")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "k must be an integer")

    def test_oversized_k_is_clamped_not_rejected(self):
        resp = make_request("/api/search?q=recoil&k=100")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )
        body = resp.json()
        self.assertLessEqual(len(body["results"]), 50)
        self.assertEqual(body["total"], len(body["results"]))

    def test_filters_game_and_type(self):
        resp = make_request("/api/search?q=recoil&game=730&type=nerf&k=5")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )
        body = resp.json()
        for r in body["results"]:
            self.assertEqual(r["change_type"], "nerf")
            self.assertTrue(r["game"] == "730" or r.get("appid") == "730")

    def test_filter_slug_game(self):
        resp = make_request("/api/search?q=recoil&game=counter-strike-2&k=5")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        for r in body["results"]:
            self.assertEqual(r["game"], "counter-strike-2")

    def test_filter_dates_valid(self):
        resp = make_request("/api/search?q=recoil&from=2024-01-01&to=2024-12-31")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )
        body = resp.json()
        for r in body["results"]:
            self.assertGreaterEqual(r["date"], "2024-01-01")
            self.assertLessEqual(r["date"], "2024-12-31")

    def test_filter_dates_from_after_to_returns_400(self):
        resp = make_request("/api/search?q=recoil&from=2024-12-31&to=2024-01-01")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "from date must be less than or equal to to date")

    def test_filter_invalid_date_format_returns_400(self):
        resp = make_request("/api/search?q=recoil&from=2024-13-40")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)

        resp2 = make_request("/api/search?q=recoil&to=invalid_date")
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)

    def test_filter_invalid_game_returns_400(self):
        resp = make_request("/api/search?q=recoil&game=INVALID_UPPERCASE")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "game must match ^[a-z0-9-]{1,64}$")

        resp2 = make_request("/api/search?q=recoil&game=semi;colon")
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)

    def test_filter_invalid_type_returns_400(self):
        resp = make_request("/api/search?q=recoil&type=superbuff")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertIn("type must be one of", resp.json().get("error"))

    def test_combined_filters(self):
        resp = make_request(
            "/api/search?q=recoil&game=counter-strike-2&type=nerf&from=2024-01-01&to=2024-12-31&k=5"
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        for r in body["results"]:
            self.assertEqual(r["game"], "counter-strike-2")
            self.assertEqual(r["change_type"], "nerf")
            self.assertGreaterEqual(r["date"], "2024-01-01")
            self.assertLessEqual(r["date"], "2024-12-31")

    def test_cache_control_present_on_200_and_absent_on_errors(self):
        resp_200 = make_request("/api/search?q=recoil")
        self.assertEqual(resp_200.status_code, 200)
        self.assertEqual(
            resp_200.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )

        resp_400 = make_request("/api/search?q=")
        self.assertEqual(resp_400.status_code, 400)
        self.assertNotIn("Cache-Control", resp_400.headers)

        with patch("patchdiff.search.service.search", side_effect=RuntimeError("Database failure")):
            resp_500 = make_request("/api/search?q=recoil")
            self.assertEqual(resp_500.status_code, 500)
            self.assertNotIn("Cache-Control", resp_500.headers)
            self.assertEqual(resp_500.json().get("error"), "Internal Server Error")

    def test_threading_lock_acquired_during_search(self):
        self.assertFalse(_search_lock.locked())
        resp = make_request("/api/search?q=recoil&k=1")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(_search_lock.locked())

    def test_dense_fallback_logged(self):
        # Verify dense_fallback field is included in log line
        import io
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            resp = make_request("/api/search?q=recoil&mode=hybrid")
            self.assertEqual(resp.status_code, 200)
        output = stdout.getvalue()
        lines = [line.strip() for line in output.splitlines() if line.strip().startswith("{")]
        self.assertTrue(lines)
        log_json = json.loads(lines[-1])
        self.assertIn("dense_fallback", log_json)
        self.assertIsInstance(log_json["dense_fallback"], bool)


class StatsHandlerTest(unittest.TestCase):
    def test_stats_success(self):
        mock_data = {"games": [{"game": "counter-strike-2", "count": 6318}]}
        with patch("patchdiff.search.timeline_stats.get_stats", return_value=mock_data), \
             patch("api.stats._get_connection", return_value=MagicMock()):
            resp = make_request("/api/stats", handler_cls=stats_handler)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "application/json")
            self.assertEqual(
                resp.headers.get("Cache-Control"),
                "public, s-maxage=3600, stale-while-revalidate=300",
            )
            body = resp.json()
            self.assertIn("games", body)
            self.assertEqual(len(body["games"]), 1)
            self.assertEqual(body["games"][0]["game"], "counter-strike-2")
            self.assertEqual(body["games"][0]["count"], 6318)

    def test_stats_500_error_has_no_cache_control(self):
        with patch("api.stats._get_connection", side_effect=RuntimeError("DB offline")):
            resp = make_request("/api/stats", handler_cls=stats_handler)
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("Cache-Control", resp.headers)
            self.assertEqual(resp.json().get("error"), "Internal Server Error")


class TimelineHandlerTest(unittest.TestCase):
    def test_timeline_success(self):
        mock_tl = {
            "timeline": {
                "item": "aug",
                "changes": [
                    {
                        "record_id": "b3f5f93df273ab1f",
                        "game": "counter-strike-2",
                        "date": "2024-02-06",
                        "version": "1.39.8.7",
                        "post_title": "Release Notes for 2/6/2024",
                        "section": "Gameplay",
                        "parent": "AUG",
                        "text": "Reduced recoil from 12 to 10",
                        "item": "AUG",
                        "item_canon": "aug",
                        "stat": "recoil",
                        "change_type": "nerf",
                        "old_value": "12",
                        "new_value": "10",
                        "validated": True,
                        "flags": "",
                        "extracted": True,
                        "url": "https://store.steampowered.com/news/app/730/view/123",
                        "score": None,
                    }
                ],
                "counts": {"buff": 0, "nerf": 1, "bug_fix": 0, "new_content": 0, "other": 0},
            }
        }
        with patch("patchdiff.search.timeline_stats.get_timeline", return_value=mock_tl), \
             patch("api.timeline._get_connection", return_value=MagicMock()):
            resp = make_request("/api/timeline?item=aug&game=counter-strike-2", handler_cls=timeline_handler)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "application/json")
            self.assertEqual(
                resp.headers.get("Cache-Control"),
                "public, s-maxage=60, stale-while-revalidate=300",
            )
            body = resp.json()
            self.assertIn("timeline", body)
            tl = body["timeline"]
            self.assertEqual(tl["item"], "aug")
            self.assertEqual(len(tl["changes"]), 1)
            self.assertEqual(tl["counts"]["nerf"], 1)

    def test_timeline_missing_item_returns_400(self):
        resp = make_request("/api/timeline?game=counter-strike-2", handler_cls=timeline_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "item is required")

    def test_timeline_empty_item_returns_400(self):
        resp = make_request("/api/timeline?item=%20%20&game=counter-strike-2", handler_cls=timeline_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "item is required")

    def test_timeline_item_too_long_returns_400(self):
        long_item = "a" * 201
        resp = make_request(f"/api/timeline?item={long_item}&game=counter-strike-2", handler_cls=timeline_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "item length must be at most 200 characters")

    def test_timeline_missing_game_returns_400(self):
        resp = make_request("/api/timeline?item=aug", handler_cls=timeline_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "game is required")

    def test_timeline_invalid_game_regex_returns_400(self):
        resp = make_request("/api/timeline?item=aug&game=INVALID_UPPER", handler_cls=timeline_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "game must match ^[a-z0-9-]{1,64}$")

    def test_timeline_500_error_has_no_cache_control(self):
        with patch("api.timeline._get_connection", side_effect=RuntimeError("DB offline")):
            resp = make_request("/api/timeline?item=aug&game=counter-strike-2", handler_cls=timeline_handler)
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("Cache-Control", resp.headers)
            self.assertEqual(resp.json().get("error"), "Internal Server Error")


class RecordHandlerTest(unittest.TestCase):
    def test_record_success(self):
        mock_row = {
            "record_id": "b3f5f93df273ab1f",
            "game": "counter-strike-2",
            "date": "2024-02-06",
            "version": "1.39.8.7",
            "post_title": "Release Notes for 2/6/2024",
            "url": "https://store.steampowered.com/news/app/730/view/123",
            "section": "Gameplay",
            "parent": "AUG",
            "text": "Reduced recoil from 12 to 10",
            "full_text": "AUG: Reduced recoil from 12 to 10\nSecond line of patch notes",
            "item": "AUG",
            "item_canon": "aug",
            "stat": "recoil",
            "change_type": "nerf",
            "old_value": "12",
            "new_value": "10",
            "validated": True,
            "flags": "",
            "extracted": True,
        }
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = mock_row
        with patch("api.record._get_connection", return_value=mock_conn):
            resp = make_request("/api/record?id=b3f5f93df273ab1f", handler_cls=record_handler)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "application/json")
            self.assertEqual(
                resp.headers.get("Cache-Control"),
                "public, s-maxage=60, stale-while-revalidate=300",
            )
            body = resp.json()
            self.assertIn("record", body)
            rec = body["record"]
            self.assertEqual(rec["record_id"], "b3f5f93df273ab1f")
            self.assertEqual(rec["post_title"], "Release Notes for 2/6/2024")
            self.assertEqual(rec["url"], "https://store.steampowered.com/news/app/730/view/123")
            self.assertEqual(rec["date"], "2024-02-06")
            self.assertEqual(rec["version"], "1.39.8.7")
            self.assertEqual(rec["full_text"], "AUG: Reduced recoil from 12 to 10\nSecond line of patch notes")
            self.assertFalse(rec["full_text_truncated"])

    def test_record_full_text_capped_at_20000_chars(self):
        long_text = "x" * 25000
        mock_row = {
            "record_id": "b3f5f93df273ab1f",
            "game": "counter-strike-2",
            "date": "2024-02-06",
            "version": "1.39.8.7",
            "post_title": "Release Notes",
            "url": "https://store.steampowered.com/news/app/730/view/123",
            "section": "",
            "parent": "",
            "text": "Reduced recoil",
            "full_text": long_text,
            "item": "AUG",
            "item_canon": "aug",
            "stat": "recoil",
            "change_type": "nerf",
            "old_value": "12",
            "new_value": "10",
            "validated": True,
            "flags": "",
            "extracted": True,
        }
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = mock_row
        with patch("api.record._get_connection", return_value=mock_conn):
            resp = make_request("/api/record?id=b3f5f93df273ab1f", handler_cls=record_handler)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                resp.headers.get("Cache-Control"),
                "public, s-maxage=60, stale-while-revalidate=300",
            )
            rec = resp.json()["record"]
            self.assertEqual(len(rec["full_text"]), 20000)
            self.assertTrue(rec["full_text_truncated"])

    def test_record_not_found_returns_404_no_cache_control(self):
        mock_conn = MagicMock()
        mock_conn.execute.return_value.fetchone.return_value = None
        with patch("api.record._get_connection", return_value=mock_conn):
            resp = make_request("/api/record?id=missing12345678", handler_cls=record_handler)
            self.assertEqual(resp.status_code, 404)
            self.assertNotIn("Cache-Control", resp.headers)
            self.assertEqual(resp.json().get("error"), "Record not found")

    def test_record_missing_or_empty_id_returns_400(self):
        resp = make_request("/api/record", handler_cls=record_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "id is required")

        resp2 = make_request("/api/record?id=%20%20", handler_cls=record_handler)
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)
        self.assertEqual(resp2.json().get("error"), "id is required")

    def test_record_invalid_id_returns_400(self):
        resp = make_request("/api/record?id=bad;id", handler_cls=record_handler)
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "id must match ^[A-Za-z0-9_-]{1,64}$")

        long_id = "a" * 65
        resp2 = make_request(f"/api/record?id={long_id}", handler_cls=record_handler)
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)

    def test_record_500_error_has_no_cache_control(self):
        with patch("api.record._get_connection", side_effect=RuntimeError("DB offline")):
            resp = make_request("/api/record?id=b3f5f93df273ab1f", handler_cls=record_handler)
            self.assertEqual(resp.status_code, 500)
            self.assertNotIn("Cache-Control", resp.headers)
            self.assertEqual(resp.json().get("error"), "Internal Server Error")


if __name__ == "__main__":
    unittest.main()
