"""M2: re-ID baselines and trained models on Market-1501, plus CPU cost per person crop.

    python scripts/eval_reid.py clip --data DATA          # zero-shot CLIP ViT-B/16 image embeddings (GPU recommended)
    python scripts/eval_reid.py cpu-speed                  # ms per crop on this CPU for each architecture
    python scripts/eval_reid.py report                     # runs/*/results.json + baselines -> docs/results/reid_m2.md
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.join(os.path.dirname(__file__), "..")


def clip_baseline(data, device, model_name="openai/clip-vit-base-patch16"):
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from personsearch.reid import market
    from personsearch.reid.evaluate import evaluate
    _, query, gallery = market.load(data)
    proc = CLIPImageProcessor.from_pretrained(model_name)
    model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device).eval()

    @torch.no_grad()
    def feats(items, bs=256):
        out = []
        for k in range(0, len(items), bs):
            ims = [Image.open(i.path).convert("RGB") for i in items[k:k + bs]]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            out.append(torch.nn.functional.normalize(model(pixel_values=x).image_embeds, dim=1).cpu())
        return torch.cat(out).numpy()
    r = evaluate(feats(query), feats(gallery), [i.pid for i in query], [i.pid for i in gallery],
                 [i.cam for i in query], [i.cam for i in gallery])
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    json.dump(dict(model=model_name, **r), open(os.path.join(ROOT, "runs", "clip_baseline.json"), "w"), indent=1)
    print(r)


def cpu_speed(batch=16, reps=10):
    from personsearch.reid.model import ReIDNet
    torch.set_num_threads(os.cpu_count())
    out = {}
    for arch in ("resnet50", "resnet18", "mobilenetv3"):
        m = ReIDNet(arch, 751, pretrained=False).eval()
        x = torch.randn(batch, 3, 256, 128)
        with torch.no_grad():
            m(x)
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                m(x)
                ts.append(time.perf_counter() - t0)
        out[arch] = dict(ms_per_crop=1000 * float(np.median(ts)) / batch, params_M=sum(p.numel() for p in m.parameters()) / 1e6)
        print(arch, out[arch], flush=True)
    json.dump(out, open(os.path.join(ROOT, "outputs", "reid_cpu_speed.json"), "w"), indent=1)


def report():
    speed = json.load(open(os.path.join(ROOT, "outputs", "reid_cpu_speed.json")))
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs", "reid_*", "results.json"))):
        rows.append(json.load(open(f)))
    clip = json.load(open(os.path.join(ROOT, "runs", "clip_baseline.json")))
    L = ["# M2: person re-identification on Market-1501", "",
         "Standard protocol: 3,368 queries against 19,732 gallery boxes of 750 people never seen in training; "
         "gallery boxes of the same person from the same camera are excluded. Features are L2-normalised, "
         "ranked by cosine; trained models average the image and its mirror.", "",
         "| model | training | rank-1 | rank-5 | mAP | params | CPU ms / crop |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        b = r["before"]
        L.append(f"| {r['arch']} | ImageNet only (no re-ID training) | {b['rank1']:.1%} | {b['rank5']:.1%} | {b['mAP']:.1%} | "
                 f"{r['params_M']:.1f} M | {speed[r['arch']]['ms_per_crop']:.1f} |")
    L.append(f"| CLIP ViT-B/16 | zero-shot (image encoder) | {clip['rank1']:.1%} | {clip['rank5']:.1%} | {clip['mAP']:.1%} | 86 M | – |")
    for r in rows:
        f = r["final"]
        L.append(f"| {r['arch']} | Market-1501, {r['epochs']} epochs ({r['minutes']:.0f} min on a T4) | **{f['rank1']:.1%}** | "
                 f"{f['rank5']:.1%} | **{f['mAP']:.1%}** | {r['params_M']:.1f} M | {speed[r['arch']]['ms_per_crop']:.1f} |")
    os.makedirs(os.path.join(ROOT, "docs", "results"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "results", "reid_m2.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clip", "cpu-speed", "report"])
    ap.add_argument("--data")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "clip":
        clip_baseline(a.data, a.device)
    elif a.cmd == "cpu-speed":
        cpu_speed()
    else:
        report()


if __name__ == "__main__":
    main()
