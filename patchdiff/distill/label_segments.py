"""Teacher-label segments for training. Dev-time only; production never calls the teacher.

  python -m patchdiff.distill.label_segments --per-game 40 --model <teacher-model> --base-url <url>
"""
import argparse
import json
import random
from collections import defaultdict

from patchdiff import config
from patchdiff.distill.dataset import iter_posts, read_jsonl, segment_to_row
from patchdiff.distill.teacher_prompts import SEGMENT_SCHEMA, SYSTEM, build_post_prompt
from patchdiff.extraction.llm_client import LocalLLM
from patchdiff.segmenter import segment_post


def label_post(llm, title, segs, chunk=60):
    out = {}
    for start in range(0, len(segs), chunk):
        part = segs[start:start + chunk]
        res = llm.json_chat(SYSTEM, build_post_prompt(title, part), SEGMENT_SCHEMA, name="segment_labels")
        for item in res.get("labels", []):
            i = int(item["i"])
            if 0 <= i < len(part):
                out[start + i] = (item["label"], float(item.get("confidence", 1.0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--out", default=str(config.LABELS_DIR / "segment_teacher.jsonl"))
    ap.add_argument("--per-game", type=int, default=40)
    ap.add_argument("--min-segments", type=int, default=3)
    ap.add_argument("--seed", type=int, default=470)
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key")
    a = ap.parse_args()

    llm = LocalLLM(base_url=a.base_url, model=a.model, api_key=a.api_key)
    done = {r["gid"] for r in read_jsonl(a.out)}
    by_game = defaultdict(list)
    for game, post in iter_posts(a.data_dir):
        if str(post["gid"]) not in done:
            by_game[game].append(post)

    rng = random.Random(a.seed)
    with open(a.out, "a", encoding="utf-8") as f:
        for game, posts in sorted(by_game.items()):
            rng.shuffle(posts)
            taken = 0
            for post in posts:
                if taken >= a.per_game:
                    break
                segs = segment_post(post)
                if len(segs) < a.min_segments:
                    continue
                try:
                    labels = label_post(llm, post.get("title", ""), segs)
                except Exception as e:  # noqa: BLE001 - skip posts the teacher fails on
                    print(f"[{game}] skip {post['gid']}: {e}")
                    continue
                for i, seg in enumerate(segs):
                    if i in labels:
                        f.write(json.dumps(segment_to_row(game, post, seg, *labels[i]), ensure_ascii=False) + "\n")
                f.flush()
                taken += 1
            print(f"[{game}] labeled {taken} posts")


if __name__ == "__main__":
    main()
