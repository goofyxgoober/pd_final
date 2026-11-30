"""Tests for AWS Lambda search handler against HTTP API v2 payload contract."""
import json
import os
import unittest

from lambda_search.handler import handler
from patchdiff import config  # noqa: F401  # loads .env into os.environ


@unittest.skipUnless(os.getenv("DATABASE_URL"), "DATABASE_URL not configured; skipping integration tests")
class LambdaHandlerTest(unittest.TestCase):
    def _make_event(self, query_params=None):
        event = {
            "version": "2.0",
            "routeKey": "GET /search",
            "rawPath": "/search",
            "rawQueryString": "",
            "headers": {
                "accept": "application/json",
            },
            "requestContext": {
                "http": {
                    "method": "GET",
                    "path": "/search",
                    "protocol": "HTTP/1.1",
                }
            },
        }
        if query_params is not None:
            event["queryStringParameters"] = query_params
        return event

    def test_sample_query_success_contract(self):
        event = self._make_event({"q": "recoil", "mode": "hybrid", "k": "3"})
        resp = handler(event, None)

        self.assertEqual(resp["statusCode"], 200)
        self.assertEqual(resp["headers"]["Content-Type"], "application/json")

        body = json.loads(resp["body"])
        self.assertIn("results", body)
        self.assertIn("total", body)
        self.assertEqual(body["mode"], "hybrid")
        self.assertEqual(len(body["results"]), 3)
        self.assertEqual(body["total"], 3)

        # Check result shape matches Flask schema
        expected_cols = (
            "record_id", "game", "date", "version", "section", "parent", "text", "item", "stat",
            "change_type", "old_value", "new_value", "validated", "flags", "url", "score"
        )
        first = body["results"][0]
        for col in expected_cols:
            self.assertIn(col, first)

        # Top result for "recoil" should match Flask dev_server baseline
        self.assertEqual(first["record_id"], "b3f5f93df273ab1f")
        self.assertAlmostEqual(first["score"], 0.03279, places=4)

    def test_missing_q_returns_400(self):
        # Empty queryStringParameters
        event = self._make_event({})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 400)
        body = json.loads(resp["body"])
        self.assertEqual(body.get("error"), "q is required")

        # Missing queryStringParameters entirely
        event_no_params = self._make_event(None)
        resp2 = handler(event_no_params, None)
        self.assertEqual(resp2["statusCode"], 400)
        body2 = json.loads(resp2["body"])
        self.assertEqual(body2.get("error"), "q is required")

        # q is empty string / whitespace
        event_empty_q = self._make_event({"q": "   "})
        resp3 = handler(event_empty_q, None)
        self.assertEqual(resp3["statusCode"], 400)
        body3 = json.loads(resp3["body"])
        self.assertEqual(body3.get("error"), "q is required")

    def test_long_query_returns_400(self):
        long_q = "a" * 201
        event = self._make_event({"q": long_q})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 400)
        body = json.loads(resp["body"])
        self.assertEqual(body.get("error"), "Query length must be at most 200 characters")

    def test_bad_mode_returns_400(self):
        event = self._make_event({"q": "recoil", "mode": "invalid_mode"})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 400)
        body = json.loads(resp["body"])
        self.assertEqual(body.get("error"), "mode must be hybrid, bm25 or dense")

    def test_bad_k_returns_400(self):
        event = self._make_event({"q": "recoil", "k": "not_an_integer"})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 400)
        body = json.loads(resp["body"])
        self.assertEqual(body.get("error"), "k must be an integer")

    def test_oversized_k_is_clamped_not_rejected(self):
        event = self._make_event({"q": "recoil", "k": "100"})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 200)
        body = json.loads(resp["body"])
        self.assertLessEqual(len(body["results"]), 50)
        self.assertEqual(body["total"], len(body["results"]))

    def test_filters_game_and_type(self):
        event = self._make_event({"q": "recoil", "game": "730", "type": "nerf", "k": "5"})
        resp = handler(event, None)
        self.assertEqual(resp["statusCode"], 200)
        body = json.loads(resp["body"])
        for r in body["results"]:
            self.assertEqual(r["change_type"], "nerf")


if __name__ == "__main__":
    unittest.main()
