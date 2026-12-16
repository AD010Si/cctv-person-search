"""Clean CPU timing (run with nothing else busy): each detector on the same 50 full-HD MOT17-04 frames.

    python scripts/benchmark_cpu.py        # -> outputs/cpu_benchmark.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.mot import frame_path, seq_info  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    from ultralytics import YOLO
    info = seq_info(os.path.join(ROOT, "data", "MOT17", "train", "MOT17-04-FRCNN"))
    frames = [frame_path(info, f) for f in range(1, 51)]
    out = {}
    for model, imgsz in (("yolo11n", 640), ("yolo11s", 640), ("yolo11n", 1280), ("yolo11s", 1280)):
        m = YOLO(os.path.join(ROOT, "models", f"{model}.pt"))
        m.predict(frames[0], imgsz=imgsz, classes=[0], verbose=False)
        ts = []
        for p in frames:
            t0 = time.perf_counter()
            m.predict(p, imgsz=imgsz, conf=0.05, classes=[0], verbose=False)
            ts.append(time.perf_counter() - t0)
        out[f"{model}_{imgsz}"] = 1000 * float(np.median(ts))
        print(model, imgsz, f"{out[f'{model}_{imgsz}']:.0f} ms/frame", flush=True)
    json.dump(out, open(os.path.join(ROOT, "outputs", "cpu_benchmark.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
