"""Run a COCO-pretrained YOLO person detector on the MOT17 training sequences and cache the boxes.

No MOT17 training: the detector has never seen these videos, so all 7 sequences are fair for evaluation.

    python scripts/detect.py --model yolo11n.pt --imgsz 640     # -> outputs/dets/yolo11n_640/MOT17-XX.npy
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.mot import frame_path, seq_info  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)     # low: ByteTrack uses low-score boxes too
    ap.add_argument("--seqs", default="all")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, "models", a.model) if os.path.exists(os.path.join(ROOT, "models", a.model)) else a.model)
    tag = f"{os.path.splitext(os.path.basename(a.model))[0]}_{a.imgsz}"
    out_dir = os.path.join(ROOT, "outputs", "dets", tag)
    os.makedirs(out_dir, exist_ok=True)
    seqs = sorted(glob.glob(os.path.join(ROOT, "data", "MOT17", "train", "MOT17-*-FRCNN")))
    if a.seqs != "all":
        seqs = [s for s in seqs if any(f"MOT17-{k}-" in s for k in a.seqs.split(","))]
    timing = {}
    for sd in seqs:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        path = os.path.join(out_dir, f"{name}.npy")
        if os.path.exists(path):
            continue
        rows, ts = [], []
        for f in range(1, info["length"] + 1):
            t0 = time.perf_counter()
            r = model.predict(frame_path(info, f), imgsz=a.imgsz, conf=a.conf, classes=[0], verbose=False)[0]
            ts.append(time.perf_counter() - t0)
            b = r.boxes
            for xyxy, s in zip(b.xyxy.numpy(), b.conf.numpy()):
                rows.append([f, *xyxy, s])
        np.save(path, np.array(rows, np.float32).reshape(-1, 6))
        timing[name] = dict(frames=len(ts), ms_per_frame=1000 * float(np.median(ts)))
        print(name, timing[name], flush=True)
    tf = os.path.join(out_dir, "timing.json")
    old = json.load(open(tf)) if os.path.exists(tf) else {}
    json.dump({**old, **timing}, open(tf, "w"), indent=1)


if __name__ == "__main__":
    main()
