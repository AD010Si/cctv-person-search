"""M2: train a re-ID embedding on Market-1501 (the "Bag of Tricks" recipe, without center loss).

Recipe: 256x128 input, flip + pad/crop + random erasing, P x K = 16 x 4 batches, ID loss with label smoothing on
the BNNeck feature + batch-hard triplet (margin 0.3) on the pooled feature, Adam 3.5e-4 with a 10-epoch linear
warmup and x0.1 steps. Evaluated with the standard protocol (same person + same camera removed from the gallery).

    python scripts/train_reid.py --data data/market/Market-1501-v15.09.15 --arch resnet50 --epochs 120
    # -> runs/reid_<arch>/{best.pt (fp16), log.json, results.json}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.reid import market  # noqa: E402
from personsearch.reid.evaluate import evaluate  # noqa: E402
from personsearch.reid.losses import batch_hard_triplet, smoothed_ce  # noqa: E402
from personsearch.reid.model import ReIDNet  # noqa: E402
from personsearch.reid.sampler import PKSampler  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([T.Resize((256, 128)), T.RandomHorizontalFlip(), T.Pad(10), T.RandomCrop((256, 128)),
                      T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.5, value="random")])
TEST_TF = T.Compose([T.Resize((256, 128)), T.ToTensor(), T.Normalize(MEAN, STD)])


class Images(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        return self.tf(Image.open(it.path).convert("RGB")), it.pid


@torch.no_grad()
def extract(model, items, device, bs=256, workers=4):
    dl = DataLoader(Images(items, TEST_TF), batch_size=bs, num_workers=workers)
    feats = []
    for x, _ in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            feats.append(model.embed(x.to(device)).float().cpu())
    return torch.cat(feats).numpy()


def test(model, query, gallery, device):
    qf, gf = extract(model, query, device), extract(model, gallery, device)
    return evaluate(qf, gf, [i.pid for i in query], [i.pid for i in gallery],
                    [i.cam for i in query], [i.cam for i in gallery])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--steps", default="40,70")
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device(a.device)
    train, query, gallery = market.load(a.data)
    out = os.path.join(a.out, f"reid_{a.arch}")
    os.makedirs(out, exist_ok=True)
    n_cls = len({i.pid for i in train})
    print(f"train {len(train)} boxes / {n_cls} people, query {len(query)}, gallery {len(gallery)}", flush=True)

    model = ReIDNet(a.arch, n_cls).to(device)
    before = test(model, query, gallery, device)               # ImageNet features, no re-ID training
    print("before training", before, flush=True)
    dl = DataLoader(Images(train, TRAIN_TF), batch_size=a.p * a.k, sampler=PKSampler([i.pid for i in train], a.p, a.k),
                    num_workers=a.workers, drop_last=True, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=5e-4)
    steps = [int(s) for s in a.steps.split(",")]

    def lr_at(ep):
        warm = min(1.0, 0.1 + 0.9 * ep / 10)
        return a.lr * warm * 0.1 ** sum(ep >= s for s in steps)

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    log, best, t0 = [], None, time.time()
    for ep in range(a.epochs):
        for g in opt.param_groups:
            g["lr"] = lr_at(ep)
        model.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                f, logits = model(x)
                loss = smoothed_ce(logits, y) + batch_hard_triplet(f.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(y)
            n += len(y)
        row = dict(epoch=ep + 1, lr=lr_at(ep), loss=tot / n, minutes=(time.time() - t0) / 60)
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            row.update(test(model, query, gallery, device))
            if best is None or row["mAP"] > best["mAP"]:
                best = dict(row)
                torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                           os.path.join(out, "best.pt"))
        log.append(row)
        print(row, flush=True)
    final = log[-1]
    json.dump(log, open(os.path.join(out, "log.json"), "w"), indent=1)
    json.dump(dict(arch=a.arch, before=before, final={k: final[k] for k in ("rank1", "rank5", "rank10", "mAP")},
                   best_epoch=best["epoch"], epochs=a.epochs, minutes=final["minutes"],
                   params_M=sum(p.numel() for p in model.parameters()) / 1e6, args=vars(a)),
              open(os.path.join(out, "results.json"), "w"), indent=1)
    print("FINAL", final, flush=True)


if __name__ == "__main__":
    main()
