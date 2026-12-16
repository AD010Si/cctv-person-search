"""MOT17 reading and the official evaluation preprocessing.

gt.txt rows: frame, id, x, y, w, h, considered (0/1), class, visibility. Class 1 = pedestrian. Following the
MOTChallenge devkit (and TrackEval), before scoring:
  - a predicted box matched (IoU >= 0.5, Hungarian) to a DISTRACTOR is dropped, not counted as a false
    positive: person on vehicle (2), static person (7), distractor (8), reflection (12);
  - only pedestrians with considered = 1 are kept as ground truth.
Without this, MOTA is unfairly low (people sitting on benches, reflections in windows).
"""
import configparser
import os

import numpy as np

from .tracking.track import iou_matrix, match

DISTRACTORS = (2, 7, 8, 12)


def seq_info(seq_dir):
    c = configparser.ConfigParser()
    c.read(os.path.join(seq_dir, "seqinfo.ini"))
    s = c["Sequence"]
    return dict(name=s["name"], fps=float(s["frameRate"]), length=int(s["seqLength"]),
                width=int(s["imWidth"]), height=int(s["imHeight"]), img_dir=os.path.join(seq_dir, s["imDir"]),
                ext=s["imExt"])


def frame_path(info, frame):
    return os.path.join(info["img_dir"], f"{frame:06d}{info['ext']}")


def load_gt(seq_dir):
    """(N, 9) float array as in gt.txt, with boxes converted to x1, y1, x2, y2."""
    g = np.loadtxt(os.path.join(seq_dir, "gt", "gt.txt"), delimiter=",", ndmin=2)
    g[:, 4] += g[:, 2]
    g[:, 5] += g[:, 3]
    return g


def load_public_dets(seq_dir):
    """MOT17's public detections (here: Faster R-CNN) as {frame: (N, 6) [x1, y1, x2, y2, score, 0]}."""
    d = np.loadtxt(os.path.join(seq_dir, "det", "det.txt"), delimiter=",", ndmin=2)
    out = {}
    for f in np.unique(d[:, 0]).astype(int):
        r = d[d[:, 0] == f]
        out[f] = np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5], r[:, 6], np.zeros(len(r))]
    return out


def prepare(gt, hyp, frames=None, iou_thresh=0.5):
    """Apply the devkit preprocessing.

    gt: load_gt() array. hyp: (M, 6) rows [frame, id, x1, y1, x2, y2]. frames: optional set of frames to keep.
    Returns (gt_rows, hyp_rows) as (N, 6) arrays [frame, id, x1, y1, x2, y2] ready for metrics.evaluate().
    """
    hyp = np.asarray(hyp, float).reshape(-1, 6)
    if frames is not None:
        gt = gt[np.isin(gt[:, 0], list(frames))]
        hyp = hyp[np.isin(hyp[:, 0], list(frames))]
    keep_h = np.ones(len(hyp), bool)
    for f in np.unique(gt[:, 0]):
        gi = np.nonzero(gt[:, 0] == f)[0]
        hi = np.nonzero(hyp[:, 0] == f)[0]
        if not len(hi):
            continue
        cost = 1 - iou_matrix(gt[gi, 2:6], hyp[hi, 2:6])
        pairs, _, _ = match(cost, 1 - iou_thresh)
        for a, b in pairs:
            if int(gt[gi[a], 7]) in DISTRACTORS:
                keep_h[hi[b]] = False
    ped = (gt[:, 7] == 1) & (gt[:, 6] == 1)
    return gt[ped][:, :6], hyp[keep_h]
