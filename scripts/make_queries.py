import sqlite3, json, random, sys
db = sys.argv[1] if len(sys.argv) > 1 else "data/patchdiff.db"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
c = sqlite3.connect(db); c.row_factory = sqlite3.Row
rows = c.execute("""SELECT record_id, item, stat, change_type FROM records
                    WHERE extracted=1 AND validated=1 AND item!='' AND stat!=''""").fetchall()
random.seed(0); random.shuffle(rows)
with open("data/labels/search_gold.jsonl", "w") as f:
    for r in rows[:n]:
        f.write(json.dumps({"query": f"{r['item']} {r['stat']} {r['change_type']}",
                            "relevant": [r["record_id"]]}) + "\n")
print("wrote", min(n, len(rows)))
