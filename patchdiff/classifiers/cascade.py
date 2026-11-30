"""Student -> smoothing -> (optional) LLM fallback for the uncertain middle band."""
import json

from patchdiff import config
from patchdiff.classifiers.smoothing import smooth


def classify_segments(segs, clf, embedder, low=None, high=None, fallback=None, uncertain_log=None):
    """Returns [(label, score, source)] aligned with segs. fallback(seg) -> True/False/None."""
    low = config.SEG_LOW if low is None else low
    high = config.SEG_HIGH if high is None else high
    probs = smooth(segs, clf.predict_proba(segs, embedder))
    base = "heuristic" if getattr(clf, "embed_model", "") == "heuristic" else "student"
    out = []
    for seg, p in zip(segs, probs):
        p = float(p)
        if p >= high:
            out.append(("change", p, base))
        elif p <= low:
            out.append(("non_change", p, base))
        else:
            verdict = fallback(seg) if fallback else None
            if uncertain_log is not None:
                uncertain_log.write(json.dumps({"context": seg.context, "score": p, "llm": verdict}) + "\n")
            if verdict is None:
                out.append(("change" if p >= 0.5 else "non_change", p, base))
            else:
                out.append(("change" if verdict else "non_change", p, "llm_fallback"))
    return out


def patch_density(results):
    return sum(1 for r in results if r[0] == "change") / len(results) if results else 0.0


def llm_fallback(llm):
    """Build a fallback callable that asks the local LLM about a single segment."""
    from patchdiff.distill.teacher_prompts import (
        SEGMENT_SCHEMA,
        SYSTEM,
        build_post_prompt,
    )

    def ask(seg):
        try:
            res = llm.json_chat(SYSTEM, build_post_prompt("", [seg]), SEGMENT_SCHEMA, name="segment_labels")
            labels = res.get("labels", []) if isinstance(res, dict) else []
            return labels[0]["label"] == "change" if labels else None
        except Exception:  # noqa: BLE001 - a failed fallback must never break the pipeline
            return None
    return ask
