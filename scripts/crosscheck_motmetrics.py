"""Check our CLEAR-MOT / IDF1 code against py-motmetrics on the same preprocessed boxes.

Public FRCNN detections + ByteTrack (default settings), second half of all 7 sequences.

    pip install motmetrics && python scripts/crosscheck_motmetrics.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
if not hasattr(np, "asfarray"):                       # motmetrics 1.4 still calls the NumPy 1 name
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype)
import motmetrics as mm  # noqa: E402

import eval_tracking as E  # noqa: E402
from personsearch.mot import load_gt, prepare, seq_info  # noqa: E402
from personsearch.tracking import ByteTrack  # noqa: E402
from personsearch.tracking.metrics import combine, evaluate  # noqa: E402


def xywh(b):
    return np.c_[b[:, 2], b[:, 3], b[:, 4] - b[:, 2], b[:, 5] - b[:, 3]]


def main():
    dets = E.det_source("public_frcnn")
    ours, accs = [], []
    for sd in E.SEQS:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        frames = E.halves(info)["second"]
        tr = ByteTrack(track_thresh=0.5, new_track_thresh=0.6, match_thresh=0.8, track_buffer=int(info["fps"]))
        hyp = []
        for f in frames:
            for tid, x1, y1, x2, y2, *_ in tr.update(dets[name].get(f, np.zeros((0, 6)))):
                if (x2 - x1) * (y2 - y1) >= 100:
                    hyp.append([f, tid, x1, y1, x2, y2])
        g, h = prepare(load_gt(sd), hyp, frames=set(frames))
        ours.append(evaluate(g, h))
        acc = mm.MOTAccumulator(auto_id=False)
        for f in frames:
            G, H = g[g[:, 0] == f], h[h[:, 0] == f]
            acc.update(G[:, 1].astype(int), H[:, 1].astype(int), mm.distances.iou_matrix(xywh(G), xywh(H), max_iou=0.5),
                       frameid=f)
        accs.append(acc)
    c = combine(ours)
    o = mm.metrics.create().compute_many(accs, metrics=["mota", "idf1", "num_switches", "num_false_positives", "num_misses"],
                                         generate_overall=True).loc["OVERALL"]
    print(f"ours        MOTA {c['MOTA']:.2%}  IDF1 {c['IDF1']:.2%}  IDSW {c['IDSW']}  FP {c['FP']}  FN {c['FN']}")
    print(f"motmetrics  MOTA {o.mota:.2%}  IDF1 {o.idf1:.2%}  IDSW {o.num_switches}  FP {o.num_false_positives}  FN {o.num_misses}")


if __name__ == "__main__":
    main()
