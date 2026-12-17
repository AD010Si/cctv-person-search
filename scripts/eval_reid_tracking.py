"""M3: does re-ID help the tracker? ByteTrack vs ByteTrack + appearance on MOT17, same half protocol as M1.

Four variants, each tuned on the first half (max IDF1) and reported on the second:
  ByteTrack (M1 settings) | + appearance in matching | + re-attach of lost tracks | + both
The base ByteTrack thresholds are M1's tuned ones for that detector; the re-ID variants also tune the lost-track
buffer, since an appearance check makes keeping lost tracks longer safer.

Before that, a domain check: Market-1501 embeddings on MOT17 people (ground-truth identities), same person
>= 1 s apart vs different people in the same sequence.

    python scripts/embed_dets.py --source public_frcnn       # and yolo11n_1280
    python scripts/eval_reid_tracking.py --arch mobilenetv3  # -> docs/results/reid_tracking_m3.md
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import eval_tracking as E  # noqa: E402
from personsearch.mot import load_gt, prepare, seq_info  # noqa: E402
from personsearch.tracking import ByteTrack  # noqa: E402
from personsearch.tracking.metrics import combine, evaluate  # noqa: E402
from personsearch.tracking.track import iou_matrix  # noqa: E402

ROOT = E.ROOT
SOURCES = ("public_frcnn", "yolo11n_1280")


def load_feats(source, arch, dets):
    """name -> {frame: (N, D) float32 aligned with dets[name][frame]}"""
    out = {}
    for name in dets:
        z = np.load(os.path.join(ROOT, "outputs", "emb", f"{source}_{arch}", f"{name}.npz"))
        rows = np.concatenate([[0], np.cumsum(z["counts"])])
        feats = z["feats"].astype(np.float32)
        out[name] = {int(f): feats[rows[k]:rows[k + 1]] for k, f in enumerate(z["frames"]) if z["counts"][k]}
        for f, d in dets[name].items():
            assert len(out[name].get(f, ())) == len(d), (name, f)
    return out


def run(params, dets, feats, half, min_box_area=100):
    results, n_frames, t_track = [], 0, 0.0
    for sd in E.SEQS:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        frames = E.halves(info)[half]
        p = dict(params)
        p["track_buffer"] = int(round(p.pop("buffer_s") * info["fps"]))
        tr = ByteTrack(**p)
        use = p.get("appearance_thresh") is not None or p.get("reattach_thresh") is not None
        hyp = []
        for f in frames:
            d = dets[name].get(f, np.zeros((0, 6)))
            t0 = time.perf_counter()
            out = tr.update(d, feats=feats[name].get(f, np.zeros((0, 1))) if use else None)
            t_track += time.perf_counter() - t0
            for tid, x1, y1, x2, y2, *_ in out:
                if (x2 - x1) * (y2 - y1) >= min_box_area:
                    hyp.append([f, tid, x1, y1, x2, y2])
        n_frames += len(frames)
        g, h = prepare(load_gt(sd), hyp, frames=set(frames))
        r = evaluate(g, h)
        r["seq"] = name
        results.append(r)
    out = combine(results)
    out["per_seq"] = results
    out["track_ms"] = 1000 * t_track / n_frames
    return out


_CTX = None


def _score(params):
    dets, feats = _CTX
    return run(params, dets, feats, "first")["IDF1"]


def tune(grid, dets, feats):
    global _CTX
    _CTX = (dets, feats)
    with mp.get_context("fork").Pool(4) as pool:
        scores = pool.map(_score, grid)
    return grid[int(np.argmax(scores))]


def variants(base):
    b = {k: v for k, v in base.items() if k != "buffer_s"}
    app = [0.2, 0.25, 0.3]
    re = [(t, r) for t in (0.15, 0.2, 0.25) for r in (1.0, 2.0)]
    buf = [1.0, 2.0, 4.0]
    return {
        "ByteTrack (M1)": [dict(base)],
        "+ appearance in matching": [dict(b, buffer_s=s, appearance_thresh=a) for a, s in itertools.product(app, buf)],
        "+ re-attach lost tracks": [dict(b, buffer_s=s, reattach_thresh=t, reattach_radius=r)
                                    for (t, r), s in itertools.product(re, buf)],
        "+ both": [dict(b, buffer_s=s, appearance_thresh=a, reattach_thresh=t, reattach_radius=r)
                   for a, (t, r), s in itertools.product(app, re, buf)],
    }


def domain_check(dets, feats, rng=np.random.default_rng(0), n_pairs=20000):
    """Embeddings of detections that match a GT person (IoU >= 0.7): same person >= 1 s apart vs others."""
    same, diff = [], []
    for sd in E.SEQS:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        gt = load_gt(sd)
        gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
        ids, frames, fs = [], [], []
        for f, d in dets[name].items():
            F = feats[name][f]
            ok = np.isfinite(F[:, 0])
            g = gt[gt[:, 0] == f]
            if not ok.any() or not len(g):
                continue
            iou = iou_matrix(d[ok, :4], g[:, 2:6])
            for i, j in zip(*np.nonzero(iou >= 0.7)):
                ids.append(g[j, 1])
                frames.append(f)
                fs.append(F[ok][i] / np.linalg.norm(F[ok][i]))
        ids, frames, fs = np.array(ids), np.array(frames), np.array(fs)
        a, b = rng.integers(0, len(ids), (2, n_pairs))
        s = (ids[a] == ids[b]) & (np.abs(frames[a] - frames[b]) >= info["fps"])
        dd = ids[a] != ids[b]
        dist = (1 - np.sum(fs[a] * fs[b], 1)) / 2
        same.append(dist[s])
        diff.append(dist[dd])
    same, diff = np.concatenate(same), np.concatenate(diff)
    # AUC = P(a random same-person pair is closer than a random different-person pair)
    allv = np.concatenate([same, diff])
    ranks = np.argsort(np.argsort(allv)) + 1
    auc = 1 - (ranks[:len(same)].sum() - len(same) * (len(same) + 1) / 2) / (len(same) * len(diff))
    q = lambda v, p: float(np.quantile(v, p))  # noqa: E731
    return dict(auc=float(auc), same_median=q(same, 0.5), same_p90=q(same, 0.9), diff_p10=q(diff, 0.1),
                diff_median=q(diff, 0.5), n_same=len(same), n_diff=len(diff),
                diff_below_015=float((diff <= 0.15).mean()), same_below_015=float((same <= 0.15).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenetv3")
    a = ap.parse_args()
    m1 = json.load(open(os.path.join(ROOT, "outputs", "tracking_m1.json")))
    res = {}
    L = [f"# M3: re-ID inside the tracker (MOT17, {a.arch} trained on Market-1501)", ""]
    for src in SOURCES:
        dets = E.det_source(src)
        feats = load_feats(src, a.arch, dets)
        timing = json.load(open(os.path.join(ROOT, "outputs", "emb", f"{src}_{a.arch}", "timing.json")))
        n_frames = sum(seq_info(sd)["length"] for sd in E.SEQS)
        dom = domain_check(dets, feats)
        print(src, dom, flush=True)
        rows = {}
        for label, grid in variants(m1[f"{src}|bytetrack"]["settings"]).items():
            p = tune(grid, dets, feats)
            r = run(p, dets, feats, "second")
            rows[label] = (p, r)
            print(src, label, p, f"IDF1 {r['IDF1']:.3f} MOTA {r['MOTA']:.3f} IDSW {r['IDSW']}", flush=True)
        res[src] = dict(domain=dom, crops_per_frame=timing["crops"] / n_frames, ms_per_crop=timing["ms_per_crop"],
                        rows={k: dict(settings=p, **{m: r[m] for m in ("MOTA", "IDF1", "IDSW", "FP", "FN", "track_ms")},
                                      per_seq=[{m: s[m] for m in ("seq", "IDF1", "IDSW")} for s in r["per_seq"]])
                              for k, (p, r) in rows.items()})
    json.dump(res, open(os.path.join(ROOT, "outputs", "reid_tracking_m3.json"), "w"), indent=1)

    L += ["Do Market-1501 embeddings still tell people apart on MOT17 (other cameras, other cities, often tiny and "
          "occluded)? Detections matched to ground-truth people (IoU >= 0.7); distance = (1 - cosine) / 2.", "",
          "| detections | AUC same vs different person | median distance, same person (>= 1 s apart) | "
          "median distance, different people | different-people pairs closer than 0.15 |", "|---|---:|---:|---:|---:|"]
    for src in SOURCES:
        d = res[src]["domain"]
        L.append(f"| {src} | {d['auc']:.3f} | {d['same_median']:.3f} | {d['diff_median']:.3f} | {d['diff_below_015']:.1%} |")
    L += ["", "Tracking, second half of the 7 sequences, each variant tuned on the first half:", "",
          "| detector | tracker | MOTA | IDF1 | ID switches | FP | FN | settings (from first half) |",
          "|---|---|---:|---:|---:|---:|---:|---|"]
    for src in SOURCES:
        for label, r in res[src]["rows"].items():
            s = ", ".join(f"{k}={v}" for k, v in r["settings"].items()
                          if k in ("buffer_s", "appearance_thresh", "reattach_thresh", "reattach_radius"))
            L.append(f"| {src} | {label} | {r['MOTA']:.1%} | {r['IDF1']:.1%} | {r['IDSW']} | {r['FP']} | {r['FN']} | {s} |")
    L += ["", "ID switches per sequence (second half), ByteTrack → + both:", "",
          "| sequence | " + " | ".join(SOURCES) + " |", "|---|" + "---:|" * len(SOURCES)]
    for k, seq in enumerate(r["per_seq"]):
        cells = []
        for src in SOURCES:
            rr = res[src]["rows"]
            cells.append(f"{rr['ByteTrack (M1)']['per_seq'][k]['IDSW']} → {rr['+ both']['per_seq'][k]['IDSW']}")
        L.append(f"| {seq['seq']} | " + " | ".join(cells) + " |")
    L += ["", "CPU cost of appearance (embedding every box scoring >= 0.4, batched, no flip):", ""]
    for src in SOURCES:
        x = res[src]
        L.append(f"- {src}: {x['crops_per_frame']:.1f} crops per frame × {x['ms_per_crop']:.1f} ms = "
                 f"**{x['crops_per_frame'] * x['ms_per_crop']:.0f} ms per frame** on top of detection; "
                 f"tracker {x['rows']['ByteTrack (M1)']['track_ms']:.1f} → {x['rows']['+ both']['track_ms']:.1f} ms.")
    os.makedirs(os.path.join(ROOT, "docs", "results"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "results", "reid_tracking_m3.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
