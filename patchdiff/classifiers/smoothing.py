"""Context smoothing: blend each segment's score with its section mean and immediate neighbours."""
import numpy as np


def smooth(segs, probs, section_weight=0.25, neighbor_weight=0.2):
    probs = np.asarray(probs, dtype=float)
    if len(probs) == 0:
        return probs
    by_section = {}
    for s, p in zip(segs, probs):
        by_section.setdefault(s.section, []).append(p)
    sec_mean = {k: float(np.mean(v)) for k, v in by_section.items()}
    out = np.empty_like(probs)
    for i, s in enumerate(segs):
        nbrs = [probs[j] for j in (i - 1, i + 1) if 0 <= j < len(segs) and segs[j].section == s.section]
        nbr = float(np.mean(nbrs)) if nbrs else probs[i]
        out[i] = ((1 - section_weight - neighbor_weight) * probs[i]
                  + section_weight * sec_mean[s.section] + neighbor_weight * nbr)
    return out
