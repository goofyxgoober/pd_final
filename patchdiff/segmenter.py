"""Segment-level view of a post: wraps records.segment() and builds DB rows (no LLM, no classifier)."""
import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime

VERSION_RE = re.compile(r"\b\d+\.\d+[a-z]?(?:\.\d+)?\b")


@dataclass
class Segment:
    idx: int
    section: str
    depth: int
    parent: str
    text: str
    position: float = 0.0

    @property
    def context(self):
        """'section > parent > text' string fed to the embedder / teacher."""
        return " > ".join(p for p in (self.section, self.parent, self.text) if p)


def segment_post(post):
    """Split one Steam post into Segments. Delegates to records.segment -> (section, depth, parent, text)."""
    from patchdiff.records import segment
    items = segment(post.get("contents", ""))
    n = len(items)
    return [Segment(i, s or "", d or 0, p or "", t, i / max(n - 1, 1))
            for i, (s, d, p, t) in enumerate(items) if t and t.strip()]


def _date(post):
    iso = post.get("date_iso")
    if iso:
        return iso[:10]
    return datetime.fromtimestamp(int(post.get("date") or 0), UTC).strftime("%Y-%m-%d")


def build_record_rows(post, appid, game, segments=None):
    """Rows for the `records` table, extracted=0, seg_label=NULL."""
    segments = segments if segments is not None else segment_post(post)
    m = VERSION_RE.search(post.get("title", ""))
    version = m.group(0) if m else ""
    rows = []
    for s in segments:
        full = f"{s.parent}: {s.text}" if s.parent else s.text
        rid = hashlib.sha1(f"{post['gid']}|{s.idx}|{full}".encode()).hexdigest()[:16]
        rows.append((rid, str(appid), game, str(post["gid"]), post.get("url", ""), _date(post),
                     post.get("title", ""), version, s.section, s.parent, s.text, full,
                     s.idx, s.position, s.depth))
    return rows


INSERT_SQL = (
    "INSERT INTO records(record_id, appid, game, gid, url, date, post_title, version, section, "
    "parent, text, full_text, seg_idx, seg_pos, depth) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
    "ON CONFLICT (record_id) DO NOTHING"
)
