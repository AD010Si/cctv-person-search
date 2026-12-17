"""M4 (GPU, Kaggle): image-text model features for Market-1501 crops and for every query / training caption.

Person crops are tall (128 x 64). The standard CLIP preprocessing center-crops to a square, which keeps the middle
half of the person and drops the head and feet (hats, shoes, skirt length); by default crops are padded to a square
instead. `--also-center-crop` additionally stores center-cropped test features for the first model, to measure that.

    python scripts/clip_features.py --data DATA --attrs market_attribute.mat \
        --models openai/clip-vit-base-patch16 google/siglip-base-patch16-224
    # -> outputs/clip/<model>/{img_train,img_test,text}.npz
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.reid import market  # noqa: E402
from personsearch.search import attributes, queries  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def pad_square(im, fill=(124, 116, 104)):
    w, h = im.size
    s = max(w, h)
    out = Image.new("RGB", (s, s), fill)
    out.paste(im, ((s - w) // 2, (s - h) // 2))
    return out


def _vec(x):
    """transformers 4 returns a tensor from get_*_features, 5 may return a model output."""
    return x if torch.is_tensor(x) else x.pooler_output


@torch.no_grad()
def image_feats(model, proc, paths, device, pad=True, bs=256):
    out = []
    for k in range(0, len(paths), bs):
        ims = [Image.open(p).convert("RGB") for p in paths[k:k + bs]]
        if pad:
            ims = [pad_square(im) for im in ims]
        x = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(_vec(model.get_image_features(pixel_values=x)).float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


@torch.no_grad()
def text_feats(model, proc, texts, device, siglip, bs=512):
    out = []
    for k in range(0, len(texts), bs):
        kw = dict(padding="max_length", max_length=64) if siglip else dict(padding=True)
        t = proc(text=texts[k:k + bs], return_tensors="pt", truncation=True, **kw).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(_vec(model.get_text_features(**t)).float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--attrs", required=True)
    ap.add_argument("--models", nargs="+", default=["openai/clip-vit-base-patch16"])
    ap.add_argument("--also-center-crop", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N images per split")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from transformers import AutoModel, AutoProcessor
    dev = torch.device(a.device)
    train, _, gallery = market.load(a.data)
    people = attributes.load(a.attrs)
    test_ids = set(people["test"])
    gallery = [i for i in gallery if i.pid in test_ids]           # labelled people only (no distractors)
    raw_train = market.parse_dir(os.path.join(a.data, "bounding_box_train"))
    raw_train = [i for i in raw_train if i.pid >= 0]               # original pids, not the relabelled ones
    if a.limit:
        raw_train, gallery = raw_train[:a.limit], gallery[:a.limit]
    caps = queries.train_captions(people["train"])
    texts = sorted(set(queries.all_queries_text(people["test"])) | {c for _, _, c in caps})
    print(f"train {len(raw_train)} crops, test gallery {len(gallery)} crops, {len(texts)} texts", flush=True)
    for k, name in enumerate(a.models):
        model = AutoModel.from_pretrained(name).to(dev).eval()
        proc = AutoProcessor.from_pretrained(name)
        out = os.path.join(ROOT, "outputs", "clip", name.replace("/", "__"))
        os.makedirs(out, exist_ok=True)
        for split, items in (("train", raw_train), ("test", gallery)):
            f = image_feats(model, proc, [i.path for i in items], dev)
            np.savez(os.path.join(out, f"img_{split}.npz"), feats=f, pids=np.array([i.pid for i in items]),
                     cams=np.array([i.cam for i in items]), names=np.array([os.path.basename(i.path) for i in items]))
        if k == 0 and a.also_center_crop:
            f = image_feats(model, proc, [i.path for i in gallery], dev, pad=False)
            np.savez(os.path.join(out, "img_test_centercrop.npz"), feats=f)
        tf = text_feats(model, proc, texts, dev, siglip="siglip" in name.lower())
        np.savez(os.path.join(out, "text.npz"), feats=tf, texts=np.array(texts))
        extra = {}
        if hasattr(model, "logit_scale"):
            extra["logit_scale"] = float(model.logit_scale.exp())
        if getattr(model, "logit_bias", None) is not None:
            extra["logit_bias"] = float(model.logit_bias)
        np.savez(os.path.join(out, "meta.npz"), **extra)
        print(name, "done", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
