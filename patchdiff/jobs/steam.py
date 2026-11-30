"""Steam News API access for user-submitted games (probe + incremental scrape)."""
import json
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from patchdiff import config

NEWS_API = "https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/"
STORE_API = "https://store.steampowered.com/api/appdetails"
FEEDS = "steam_community_announcements"

_lock = threading.Lock()
_last = [0.0]


class SteamError(Exception):
    pass


def _throttle(max_rps):
    with _lock:
        wait = _last[0] + 1.0 / max_rps - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-") or "game"


def fetch_page(session, appid, enddate=None, retries=4, max_rps=None):
    params = {"appid": appid, "count": 100, "maxlength": 0, "format": "json", "feeds": FEEDS}
    if enddate:
        params["enddate"] = int(enddate)
    for attempt in range(retries):
        _throttle(max_rps or config.STEAM_MAX_RPS)
        try:
            r = session.get(NEWS_API, params=params, timeout=20)
            if r.status_code == 429:
                time.sleep(2 ** (attempt + 1))
                continue
            r.raise_for_status()
            return r.json().get("appnews", {}).get("newsitems", [])
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    raise SteamError(f"Steam API failed for appid {appid}")


def probe(appid, session=None):
    """Fast validation used at submit time. Returns {appid, name, has_news}."""
    s = session or requests.Session()
    items = fetch_page(s, appid, retries=2)
    name = f"app-{appid}"
    try:
        r = s.get(STORE_API, params={"appids": appid, "filters": "basic"}, timeout=8)
        entry = r.json().get(str(appid), {})
        if entry.get("success"):
            name = entry["data"]["name"]
    except (requests.RequestException, ValueError, KeyError):
        pass
    return {"appid": str(appid), "name": name, "has_news": bool(items)}


def game_dir(data_dir, appid, name):
    data_dir = Path(data_dir)
    for p in data_dir.glob(f"{appid}_*"):
        if p.is_dir():
            return p
    p = data_dir / f"{appid}_{slugify(name)}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_existing(posts_path):
    gids, newest, oldest = set(), 0, None
    if Path(posts_path).exists():
        with open(posts_path, encoding="utf-8") as f:
            for line in f:
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                gids.add(str(p["gid"]))
                d = int(p.get("date") or 0)
                newest = max(newest, d)
                oldest = d if oldest is None else min(oldest, d)
    return gids, newest, oldest


def scrape_incremental(appid, name, data_dir, max_posts, progress=None):
    """Walk back from now; skip over the already-stored range; stop at max_posts. Returns #new posts."""
    gdir = game_dir(data_dir, appid, name)
    posts_path = gdir / "posts.jsonl"
    gids, _, existing_oldest = load_existing(posts_path)
    session, enddate, jumped, new = requests.Session(), None, False, 0
    with open(posts_path, "a", encoding="utf-8") as out:
        while len(gids) < max_posts:
            page = fetch_page(session, appid, enddate)
            if not page:
                break
            fresh = [p for p in page if str(p["gid"]) not in gids]
            for p in fresh:
                gids.add(str(p["gid"]))
                d = int(p.get("date") or 0)
                rec = {
                    "gid": str(p["gid"]), "title": p.get("title", ""), "url": p.get("url", ""),
                    "author": p.get("author", ""), "date": d,
                    "date_iso": datetime.fromtimestamp(d, UTC).isoformat(),
                    "contents": p.get("contents", ""), "tags": p.get("tags", []),
                    "feedname": p.get("feedname", ""), "appid": str(appid),
                    "fetched_at": datetime.now(UTC).isoformat(),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            new += len(fresh)
            if progress:
                progress(len(gids), 0)
            hit_known = len(fresh) < len(page)
            if hit_known and not jumped and existing_oldest:
                enddate, jumped = existing_oldest, True   # skip the range we already have
            else:
                new_end = min(int(p.get("date") or 0) for p in page)
                if enddate is not None and new_end >= enddate:
                    break   # no older posts left, we've reached the start of history
                enddate = new_end
    return new
