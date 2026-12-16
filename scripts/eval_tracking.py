"""M1: detectors x trackers on MOT17, tuned on the first half of each sequence and reported on the second half.

The ByteTrack paper's "half" protocol: tracker settings are chosen on the first half of the 7 training sequences
and scored on the second half, so no number in the report comes from settings tuned on it. Each half is tracked as
its own video (a fresh tracker at its first frame). The detector is COCO-pretrained, never trained on MOT17.

    python scripts/eval_tracking.py          # needs outputs/dets/* (scripts/detect.py) -> docs/results/tracking_m1.md
"""
import glob
import itertools
import multiprocessing as mp
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.mot import load_gt, load_public_dets, prepare, seq_info  # noqa: E402
from personsearch.tracking import ByteTrack, Sort  # noqa: E402
from personsearch.tracking.metrics import combine, evaluate  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEQS = sorted(glob.glob(os.path.join(ROOT, "data", "MOT17", "train", "MOT17-*-FRCNN")))


def halves(info):
    n = info["length"]
    return {"first": range(1, n // 2 + 1), "second": range(n // 2 + 1, n + 1)}


def det_source(tag):
    """name -> {frame: (N, 6) [x1, y1, x2, y2, score, 0]}"""
    out = {}
    for sd in SEQS:
        name = os.path.basename(sd).replace("-FRCNN", "")
        if tag == "public_frcnn":
            out[name] = load_public_dets(sd)
            continue
        a = np.load(os.path.join(ROOT, "outputs", "dets", tag, f"{name}.npy"))
        out[name] = {int(f): np.c_[a[a[:, 0] == f, 1:6], np.zeros((a[:, 0] == f).sum())] for f in np.unique(a[:, 0])}
    return out


def make_tracker(kind, params, fps):
    if kind == "sort":
        return Sort(**params)
    p = dict(params)
    p["track_buffer"] = int(round(p.pop("buffer_s") * fps))
    return ByteTrack(**p)


def run(kind, params, dets, half, min_box_area=100):
    results, n_frames, t_track = [], 0, 0.0
    for sd in SEQS:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        frames = halves(info)[half]
        tr = make_tracker(kind, params, info["fps"])
        hyp = []
        for f in frames:
            d = dets[name].get(f, np.zeros((0, 6)))
            t0 = time.perf_counter()
            out = tr.update(d)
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


SORT_GRID = [dict(det_thresh=t, iou_thresh=i, max_age=a, min_hits=3)
             for t, i, a in itertools.product([0.4, 0.5, 0.6], [0.2, 0.3], [3, 10, 30])]
BYTE_GRID = [dict(track_thresh=t, low_thresh=0.1, new_track_thresh=t + 0.1, match_thresh=m, buffer_s=b)
             for t, m, b in itertools.product([0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [0.5, 1.0, 2.0])]


_DETS = None


def _first_half_idf1(args):
    kind, params = args
    return run(kind, params, _DETS, "first")["IDF1"]


def tune(kind, grid, dets):
    """Pick the setting with the best first-half IDF1 (4 processes; fork shares the detections)."""
    global _DETS
    _DETS = dets
    with mp.get_context("fork").Pool(4) as pool:
        scores = pool.map(_first_half_idf1, [(kind, p) for p in grid])
    return grid[int(np.argmax(scores))]


def main():
    tags = ["public_frcnn"] + sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "outputs", "dets", "*"))
                                     if len(glob.glob(os.path.join(p, "MOT17-*.npy"))) == len(SEQS))
    L = ["# M1: person detection + tracking on MOT17", "",
         "7 training sequences (5,316 frames), COCO-pretrained detectors (never trained on MOT17). Tracker settings "
         "chosen on the **first half** of every sequence (max IDF1), reported on the **second half**. MOTChallenge "
         "preprocessing: boxes on distractors (static people, people on vehicles, reflections) are not false "
         "positives; only visible-flagged pedestrians count. Boxes under 100 px² are dropped.", "",
         "| detector | tracker | settings (from first half) | MOTA | IDF1 | IDSW | FP | FN | recall | precision | detector ms/frame |",
         "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    best = {}
    for tag in tags:
        dets = det_source(tag)
        bench = os.path.join(ROOT, "outputs", "cpu_benchmark.json")
        ms = json.load(open(bench)).get(tag) if os.path.exists(bench) else None
        for kind, grid in (("sort", SORT_GRID), ("bytetrack", BYTE_GRID)):
            tuned = tune(kind, grid, dets)
            r = run(kind, tuned, dets, "second")
            best[(tag, kind)] = (tuned, r)
            sett = ", ".join(f"{k}={v}" for k, v in tuned.items() if k not in ("low_thresh", "min_hits"))
            L.append(f"| {tag} | {kind} | {sett} | {r['MOTA']:.1%} | {r['IDF1']:.1%} | {r['IDSW']} | {r['FP']} | "
                     f"{r['FN']} | {r['recall']:.1%} | {r['precision']:.1%} | {f'{ms:.0f}' if ms else '–'} |")
            print(L[-1], flush=True)
    # per-sequence table for the best detector + ByteTrack
    tag = max((t for t, k in best if k == "bytetrack"), key=lambda t: best[(t, "bytetrack")][1]["IDF1"])
    r = best[(tag, "bytetrack")][1]
    L += ["", f"Per sequence, second half, {tag} + ByteTrack:", "",
          "| sequence | camera | MOTA | IDF1 | IDSW | GT people |", "|---|---|---:|---:|---:|---:|"]
    moving = {"MOT17-05", "MOT17-10", "MOT17-11", "MOT17-13"}
    for s in r["per_seq"]:
        L.append(f"| {s['seq']} | {'moving' if s['seq'] in moving else 'static'} | {s['MOTA']:.1%} | {s['IDF1']:.1%} | "
                 f"{s['IDSW']} | {s['GT_tracks']} |")
    L += ["", f"Tracker cost (ByteTrack, pure NumPy): {r['track_ms']:.2f} ms per frame."]
    os.makedirs(os.path.join(ROOT, "docs", "results"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "results", "tracking_m1.md"), "w").write("\n".join(L) + "\n")
    json.dump({f"{t}|{k}": dict(settings=v[0], **{m: v[1][m] for m in ("MOTA", "IDF1", "IDSW")})
               for (t, k), v in best.items()}, open(os.path.join(ROOT, "outputs", "tracking_m1.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
