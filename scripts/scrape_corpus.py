"""Scrape many games into data/ for classifier distillation (no DB, no jobs).

  python scripts/scrape_corpus.py --appids 730 570 1172470 --max-posts 400
"""
import argparse

from patchdiff import config
from patchdiff.jobs import steam

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--appids", nargs="+", required=True)
    ap.add_argument("--max-posts", type=int, default=400)
    a = ap.parse_args()
    for appid in a.appids:
        info = steam.probe(appid)
        if not info["has_news"]:
            print(f"{appid}: no announcements, skipping")
            continue
        n = steam.scrape_incremental(appid, info["name"], config.DATA_DIR, a.max_posts)
        print(f"{appid} ({info['name']}): +{n} posts")
