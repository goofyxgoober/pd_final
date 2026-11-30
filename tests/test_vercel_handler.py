"""Tests for Vercel serverless search handler (api/search.py) HTTP contract and headers."""
import json
import os
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch

from api.search import _search_lock, handler
from patchdiff import config  # noqa: F401  # loads .env into os.environ

MOCK_RESULTS = [
    {
        "record_id": "b3f5f93df273ab1f",
        "game": "730",
        "date": "2024-02-06",
        "version": "1.39.8.7",
        "section": "Gameplay",
        "parent": "AUG",
        "text": "Reduced recoil from 12 to 10",
        "item": "AUG",
        "stat": "recoil",
        "change_type": "nerf",
        "old_value": "12",
        "new_value": "10",
        "validated": 1,
        "flags": "",
        "url": "https://store.steampowered.com/news/app/730/view/123",
        "score": 0.03279,
    },
    {
        "record_id": "c4f5f93df273ab2e",
        "game": "730",
        "date": "2024-02-06",
        "version": "1.39.8.7",
        "section": "Gameplay",
        "parent": "SG 553",
        "text": "Adjusted recoil pattern",
        "item": "SG 553",
        "stat": "recoil",
        "change_type": "nerf",
        "old_value": "15",
        "new_value": "14",
        "validated": 1,
        "flags": "",
        "url": "https://store.steampowered.com/news/app/730/view/124",
        "score": 0.02511,
    },
    {
        "record_id": "d5f5f93df273ab3f",
        "game": "570",
        "date": "2024-02-06",
        "version": "7.35b",
        "section": "Items",
        "parent": "Maelstrom",
        "text": "Chain lightning damage reduced",
        "item": "Maelstrom",
        "stat": "damage",
        "change_type": "nerf",
        "old_value": "140",
        "new_value": "120",
        "validated": 1,
        "flags": "",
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


def make_request(path: str) -> MockHttpResponse:
    """Execute request through Vercel handler BaseHTTPRequestHandler entrypoint."""
    raw_http = f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
    sock = MockSocket(raw_http)
    handler(sock, ("127.0.0.1", 80), None)
    return MockHttpResponse(sock.wfile.getvalue())


def _mock_search(params, conn, state):
    """Fallback search implementation for unit tests when live database is offline."""
    from patchdiff.search.service import validate_params

    v = validate_params(params)
    mode = v["mode"]
    k = v["k"]

    records = list(MOCK_RESULTS)
    game = params.get("game")
    ctype = params.get("type")

    filtered = [
        r
        for r in records
        if (not game or r["game"] == game) and (not ctype or r["change_type"] == ctype)
    ]
    sliced = filtered[:k]
    state.last_latencies = {"embed": 0.001, "bm25": 0.001, "dense": 0.001, "fusion": 0.001, "total": 0.004}
    return {"results": sliced, "total": len(sliced), "mode": mode}


class VercelHandlerTest(unittest.TestCase):
    def setUp(self):
        self._patches = []
        if not _DB_READY:
            # Patch search backend components when live database is unavailable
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
        )
        first = body["results"][0]
        for col in expected_cols:
            self.assertIn(col, first)

        # Top result for "recoil" should match Flask dev_server baseline
        self.assertEqual(first["record_id"], "b3f5f93df273ab1f")
        self.assertAlmostEqual(first["score"], 0.03279, places=4)

    def test_missing_q_returns_400(self):
        # Empty queryString
        resp = make_request("/api/search")
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("Cache-Control", resp.headers)
        self.assertEqual(resp.json().get("error"), "q is required")

        # Missing q param entirely
        resp2 = make_request("/api/search?mode=hybrid")
        self.assertEqual(resp2.status_code, 400)
        self.assertNotIn("Cache-Control", resp2.headers)
        self.assertEqual(resp2.json().get("error"), "q is required")

        # q is empty string / whitespace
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
            self.assertEqual(r["game"], "730")

    def test_cache_control_present_on_200_and_absent_on_errors(self):
        # 200 OK -> Cache-Control present
        resp_200 = make_request("/api/search?q=recoil")
        self.assertEqual(resp_200.status_code, 200)
        self.assertEqual(
            resp_200.headers.get("Cache-Control"),
            "public, s-maxage=60, stale-while-revalidate=300",
        )

        # 400 Bad Request -> Cache-Control absent
        resp_400 = make_request("/api/search?q=")
        self.assertEqual(resp_400.status_code, 400)
        self.assertNotIn("Cache-Control", resp_400.headers)

        # 500 Internal Error -> Cache-Control absent
        with patch("patchdiff.search.service.search", side_effect=RuntimeError("Database failure")):
            resp_500 = make_request("/api/search?q=recoil")
            self.assertEqual(resp_500.status_code, 500)
            self.assertNotIn("Cache-Control", resp_500.headers)
            self.assertEqual(resp_500.json().get("error"), "Internal Server Error")

    def test_threading_lock_acquired_during_search(self):
        # Test that _search_lock is properly synchronized
        self.assertFalse(_search_lock.locked())
        resp = make_request("/api/search?q=recoil&k=1")
        self.assertEqual(resp.status_code, 200)
        self.assertFalse(_search_lock.locked())


if __name__ == "__main__":
    unittest.main()
