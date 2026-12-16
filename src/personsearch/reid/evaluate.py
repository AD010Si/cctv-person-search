"""Market-1501 / DukeMTMC evaluation protocol.

For each query, gallery boxes of the SAME person from the SAME camera are removed (re-ID is about finding a person
across cameras; the same camera seconds later is trivial). Distractors (pid 0) stay as non-matches.
- CMC rank-k: fraction of queries whose first correct match is within the top k.
- mAP: mean over queries of the average precision of the full ranked gallery.
"""
import numpy as np


def evaluate(qf, gf, q_pids, g_pids, q_cams, g_cams, ranks=(1, 5, 10)):
    """qf (Q, D), gf (G, D): L2-normalised features. Returns dict with rank-k and mAP (fractions)."""
    q_pids, g_pids, q_cams, g_cams = map(np.asarray, (q_pids, g_pids, q_cams, g_cams))
    sim = qf @ gf.T
    cmc_hits = np.zeros(max(ranks))
    aps, valid = [], 0
    for i in range(len(qf)):
        order = np.argsort(-sim[i])
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        match = (g_pids[order] == q_pids[i])[keep]
        if not match.any():
            continue
        valid += 1
        first = int(np.argmax(match))
        if first < len(cmc_hits):
            cmc_hits[first:] += 1
        hits = np.cumsum(match)
        precision_at_hit = hits[match] / (np.nonzero(match)[0] + 1)
        aps.append(precision_at_hit.mean())
    out = {f"rank{k}": float(cmc_hits[k - 1] / valid) for k in ranks}
    out["mAP"] = float(np.mean(aps))
    out["queries"] = valid
    return out
