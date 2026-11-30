"""Corpus iteration and labeled-segment (de)serialisation shared by the distillation scripts."""
import json
from pathlib import Path

import numpy as np

from patchdiff.segmenter import Segment


def iter_posts(data_dir):
    """Yield (game_dir_name, post) for every data/<appid>_<game>/posts.jsonl."""
    for pf in sorted(Path(data_dir).glob("*/posts.jsonl")):
        with open(pf, encoding="utf-8") as f:
            for line in f:
                try:
                    yield pf.parent.name, json.loads(line)
                except ValueError:
                    continue


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def row_to_segment(r):
    return Segment(r["idx"], r.get("section", ""), r.get("depth", 0), r.get("parent", ""),
                   r["text"], r.get("position", 0.0))


def segment_to_row(game, post, seg, label, conf):
    return {"game": game, "gid": str(post["gid"]), "title": post.get("title", ""), "idx": seg.idx,
            "section": seg.section, "depth": seg.depth, "parent": seg.parent, "text": seg.text,
            "position": seg.position, "label": label, "confidence": conf}


def rows_to_arrays(rows):
    segs = [row_to_segment(r) for r in rows]
    y = np.asarray([1 if r["label"] == "change" else 0 for r in rows], dtype=np.int64)
    games = [r["game"] for r in rows]
    gids = [r["gid"] for r in rows]
    return segs, y, games, gids
