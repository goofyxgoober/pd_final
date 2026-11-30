import argparse
import json
import random

from patchdiff import config
from patchdiff.db import connect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=config.DATABASE_URL)
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("--out", default="data/labels/search_gold.jsonl")
    args = ap.parse_args()

    c = connect(args.dsn)
    rows = c.execute("""SELECT record_id, item, stat, change_type FROM records
                        WHERE extracted = true AND validated = true AND item != '' AND stat != ''""").fetchall()
    c.close()
    random.seed(0)
    random.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows[:args.n]:
            f.write(json.dumps({"query": f"{r['item']} {r['stat']} {r['change_type']}",
                                "relevant": [r["record_id"]]}) + "\n")
    print("wrote", min(args.n, len(rows)))


if __name__ == "__main__":
    main()
