"""M3: re-ID embedding for every detection a tracker may use, cached so tracker tuning never re-runs the network.

    python scripts/embed_dets.py --source yolo11n_1280 --arch mobilenetv3
    # -> outputs/emb/<source>_<arch>/MOT17-XX.npz: frames, counts (boxes per frame, in det_source order),
    #    feats (sum(counts), D) float16, NaN rows for boxes under --min-score (never embedded)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import eval_tracking as E  # noqa: E402
from personsearch.mot import frame_path, seq_info  # noqa: E402
from personsearch.reid.model import ReIDNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_model(arch, path=None):
    m = ReIDNet(arch, 751, pretrained=False)
    sd = torch.load(path or os.path.join(ROOT, "runs", f"reid_{arch}", "best.pt"), map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return m.eval()


def crops(img, boxes):
    """BGR frame + xyxy boxes -> (N, 3, 256, 128) normalised RGB tensor, as in training."""
    h, w = img.shape[:2]
    out = []
    for x1, y1, x2, y2 in boxes:
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(w, max(x2, x1 + 2))), int(min(h, max(y2, y1 + 2)))
        c = cv2.resize(img[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR)
        out.append((c[:, :, ::-1].astype(np.float32) / 255 - MEAN) / STD)
    return torch.from_numpy(np.stack(out).transpose(0, 3, 1, 2).copy())


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--arch", default="mobilenetv3")
    ap.add_argument("--min-score", type=float, default=0.4)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    model = load_model(a.arch)
    dets = E.det_source(a.source)
    out_dir = os.path.join(ROOT, "outputs", "emb", f"{a.source}_{a.arch}")
    os.makedirs(out_dir, exist_ok=True)
    n_crops, t_net = 0, 0.0
    for sd in E.SEQS:
        info = seq_info(sd)
        name = info["name"].replace("-FRCNN", "")
        frames = list(range(1, info["length"] + 1))
        counts = [len(dets[name].get(f, ())) for f in frames]
        feats = np.full((sum(counts), model.dim), np.nan, np.float16)
        pending, row = [], 0                                   # (row, crop tensor) waiting for a batch

        def flush():
            nonlocal n_crops, t_net
            if not pending:
                return
            t0 = time.perf_counter()
            f = model.embed(torch.cat([p[1] for p in pending]), flip=False).numpy()
            t_net += time.perf_counter() - t0
            rows = np.concatenate([p[0] for p in pending])
            feats[rows] = f.astype(np.float16)
            n_crops += len(rows)
            pending.clear()

        for f, n in zip(frames, counts):
            if n:
                d = dets[name][f]
                keep = np.nonzero(d[:, 4] >= a.min_score)[0]
                if len(keep):
                    img = cv2.imread(frame_path(info, f))
                    pending.append((row + keep, crops(img, d[keep, :4])))
                if sum(len(p[0]) for p in pending) >= a.batch:
                    flush()
            row += n
        flush()
        np.savez(os.path.join(out_dir, f"{name}.npz"), frames=np.array(frames), counts=np.array(counts), feats=feats)
        print(name, f"{np.isfinite(feats[:, 0]).sum()} crops", flush=True)
    json.dump(dict(crops=n_crops, ms_per_crop=1000 * t_net / max(n_crops, 1)), open(os.path.join(out_dir, "timing.json"), "w"))
    print(f"{n_crops} crops, {1000 * t_net / max(n_crops, 1):.1f} ms per crop (network only)")


if __name__ == "__main__":
    main()
