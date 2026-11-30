"""Lightweight queries for timeline and stats endpoints.

This module intentionally does NOT import numpy, fastembed, or onnxruntime,
allowing serverless functions for /api/timeline and /api/stats to stay small
and cold-start instantly.
"""
import re
from datetime import date
from typing import Any, Dict, List, Optional


class TimelineStatsValidationError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


_GAME_REGEX = re.compile(r"^[a-z0-9-]{1,64}$")


def validate_timeline_params(params: dict) -> dict:
    if not isinstance(params, dict):
        params = {}

    item = params.get("item")
    if item is None:
        raise TimelineStatsValidationError("item is required", 400)
    item_str = str(item).strip()
    if not item_str:
        raise TimelineStatsValidationError("item is required", 400)
    if len(item_str) > 200:
        raise TimelineStatsValidationError("item length must be at most 200 characters", 400)

    game = params.get("game")
    if game is None:
        raise TimelineStatsValidationError("game is required", 400)
    game_str = str(game).strip()
    if not game_str:
        raise TimelineStatsValidationError("game is required", 400)
    if not _GAME_REGEX.match(game_str):
        raise TimelineStatsValidationError("game must match ^[a-z0-9-]{1,64}$", 400)

    return {"item": item_str, "game": game_str}


def get_timeline(conn, item: str, game: str) -> dict:
    """Fetch item change history across patches with type counts.

    Matches records where (item_canon = item OR item = item) and (game = game OR appid = game).
    Limited to 500 rows. Parameterized SQL.
    """
    sql = """
    SELECT
        record_id, game, date, version, post_title, section, parent, text,
        item, item_canon, stat, change_type, old_value, new_value,
        validated, flags, extracted, url
    FROM records
    WHERE (item_canon = %(item)s OR item = %(item)s)
      AND (game = %(game)s OR appid = %(game)s)
    ORDER BY date DESC NULLS LAST, record_id DESC
    LIMIT 500;
    """
    params = {"item": item, "game": game}
    rows = conn.execute(sql, params).fetchall()

    cols = (
        "record_id", "game", "date", "version", "post_title", "section", "parent", "text",
        "item", "item_canon", "stat", "change_type", "old_value", "new_value",
        "validated", "flags", "extracted", "url"
    )

    counts = {"buff": 0, "nerf": 0, "bug_fix": 0, "new_content": 0, "other": 0}
    changes = []

    for r in rows:
        row_dict = dict(r)
        d_val = row_dict.get("date")
        if isinstance(d_val, date):
            row_dict["date"] = d_val.isoformat()
        elif d_val is not None:
            row_dict["date"] = str(d_val)
        else:
            row_dict["date"] = ""

        # Normalize change_type and increment counts
        ctype = row_dict.get("change_type")
        if ctype in counts:
            counts[ctype] += 1
        elif row_dict.get("extracted"):
            counts["other"] += 1

        rec = {c: row_dict.get(c) for c in cols}
        # Timeline items in v1 don't have search score
        rec["score"] = None
        changes.append(rec)

    return {
        "timeline": {
            "item": item,
            "changes": changes,
            "counts": counts,
        }
    }


def get_stats(conn) -> dict:
    """Return list of games with record counts (only games with count > 0)."""
    sql = """
    SELECT game, count(*) as count
    FROM records
    WHERE game IS NOT NULL AND game != ''
    GROUP BY game
    HAVING count(*) > 0
    ORDER BY game;
    """
    rows = conn.execute(sql).fetchall()
    games = [{"game": r["game"], "count": r["count"]} for r in rows]
    return {"games": games}
