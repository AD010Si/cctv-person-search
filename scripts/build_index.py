"""Build a local search index from the M1 and M3 caches."""
import argparse
import io
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

import eval_tracking as tracking
from clip_features import image_feats
from eval_reid_tracking import load_feats
from personsearch.mot import frame_path, seq_info
from personsearch.tracking import ByteTrack

MODEL = "openai/clip-vit-base-patch16"
INDEX = Path(tracking.ROOT) / "outputs/search.npz"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def collect(info, dets, feats):
    fps = info["fps"]
    tracker = ByteTrack(track_thresh=.4, new_track_thresh=.5, match_thresh=.9,
                        track_buffer=round(2 * fps), appearance_thresh=.2,
                        reattach_thresh=.25, reattach_radius=1.)
    boxes = defaultdict(list)
    appearance = {}
    for frame in range(1, info["length"] + 1):
        rows = tracker.update(dets.get(frame, np.empty((0, 6))), feats=feats.get(frame))
        active = {t.id: t.feat for t in tracker.tracks}
        for tid, x, y, r, b, *_ in rows:
            x, r = np.clip([x, r], 0, info["width"]).astype(int)
            y, b = np.clip([y, b], 0, info["height"]).astype(int)
            if r - x < 8 or b - y < 24 or active[tid] is None:
                continue
            zone = ("Left", "Middle", "Right")[int(1.5 * (x + r) / info["width"])]
            boxes[int(tid)].append((frame, zone, (x, y, r, b)))
            appearance[int(tid)] = active[tid]
    for tid, obs in boxes.items():
        if len(obs) < round(fps / 2):
            continue
        spans = []
        for frame, zone, _ in obs:
            if spans and spans[-1][2] == zone and spans[-1][1] == frame - 1:
                spans[-1][1] = frame
            else:
                spans.append([frame, frame, zone])
        times = [[(a - 1) / fps, (b - 1) / fps, z] for a, b, z in spans]
        samples = []
        for i in (1, 3, 5):
            frame, _, box = obs[i * len(obs) // 6]
            with Image.open(frame_path(info, frame)) as im:
                crop = im.crop(box).convert("RGB")
                crop.thumbnail((192, 320))
                buf = io.BytesIO()
                crop.save(buf, "JPEG", quality=90)
                samples.append(buf.getvalue())
        yield dict(camera=info["name"].removesuffix("-FRCNN"), track=tid, spans=times), appearance[tid], samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", nargs="+", help="e.g. MOT17-09 MOT17-11")
    args = parser.parse_args()
    start = perf_counter()
    source = "yolo11n_1280"
    dets = tracking.det_source(source)
    feats = load_feats(source, "mobilenetv3", dets)
    records, reid, images = [], [], []
    for path in tracking.SEQS:
        info = seq_info(path)
        name = info["name"].removesuffix("-FRCNN")
        if args.sequences and name not in args.sequences:
            continue
        for record, vector, crops in collect(info, dets[name], feats[name]):
            records.append(record)
            reid.append(vector)
            images.extend(crops)
        print(name, len(records), "tracks so far", flush=True)
    if not records:
        parser.error("No matching tracks. Check MOT17 data and sequence names.")
    model = AutoModel.from_pretrained(MODEL).eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    vectors = image_feats(model, proc, [io.BytesIO(im) for im in images], torch.device("cpu"), bs=16)
    clip = unit(unit(vectors.astype("f")).reshape(len(records), 3, -1).mean(1))
    np.savez(INDEX, records=json.dumps(records), images=np.asarray(images[1::3]),
             reid=np.asarray(reid, dtype="f"), clip=clip, model=MODEL)
    print(f"{len(records)} tracks indexed in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
