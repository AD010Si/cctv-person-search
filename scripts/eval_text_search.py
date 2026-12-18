"""M4: natural-language person search on Market-1501, scored with the attribute labels.

Gallery: every crop of the 750 test identities (never used for training). A crop is relevant to a query when its
person has every attribute in the query. Methods (all on features from scripts/clip_features.py):
  zero-shot        query text -> text encoder, cosine to image features
  attribute heads  one logistic head per attribute on the image features, trained on the 751 train identities;
                   the query is used as structured filters (what a UI with dropdowns would send)
  adapter          small residual MLP on image features, trained on train identities with phrasing-B captions and
                   a sigmoid (multi-positive) loss; queried with phrasing-A text it never saw
Tracks: crops are also grouped per (person, camera) and averaged, the unit the search app indexes (M5).

    python scripts/eval_text_search.py --models openai__clip-vit-base-patch16 google__siglip-base-patch16-224
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from personsearch.search import attributes, queries  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ATTRS = os.path.join(ROOT, "data", "market", "attributes", "market_attribute.mat")


def norm(x):
    x = np.asarray(x, np.float32)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Invalid feature vector in input or pooled tracks")
    return x / lengths


def ranking_metrics(scores, rel, k=10):
    """scores (G,), rel (G,) bool -> AP, precision@k, hit@k."""
    order = np.argsort(-scores)
    r = rel[order]
    hits = np.cumsum(r)
    ap = float((hits[r] / (np.nonzero(r)[0] + 1)).mean()) if r.any() else 0.0
    return ap, float(r[:k].mean()), float(r[:k].any())


def evaluate(score_fn, qs, people, pids):
    """score_fn(query) -> (G,) scores. Returns per-family and overall means of AP, P@10, hit@10."""
    per = []
    unique, inverse = np.unique(pids, return_inverse=True)
    for fam, q in qs:
        rel = np.array([queries.relevant(people[p], q) for p in unique])[inverse]
        ap, p10, h10 = ranking_metrics(score_fn(q), rel)
        per.append(dict(family=fam, AP=ap, P10=p10, hit10=h10, prevalence=float(rel.mean())))
    fams = sorted({p["family"] for p in per}, key=lambda f: [p["family"] for p in per].index(f))
    out = {f: {m: float(np.mean([p[m] for p in per if p["family"] == f])) for m in ("AP", "P10", "hit10", "prevalence")}
           for f in fams}
    out["all"] = {m: float(np.mean([p[m] for p in per])) for m in ("AP", "P10", "hit10", "prevalence")}
    return out


def tracks(feats, pids, cams):
    """Mean feature per (person, camera): the stand-in for a tracked person in M5."""
    keys = sorted(set(zip(pids.tolist(), cams.tolist())))
    idx = {k: i for i, k in enumerate(keys)}
    g = np.array([idx[k] for k in zip(pids.tolist(), cams.tolist())])
    t = np.zeros((len(keys), feats.shape[1]), np.float32)
    np.add.at(t, g, feats)
    return norm(t), np.array([k[0] for k in keys])


# --- attribute heads -------------------------------------------------------------------------------------------
def atom_labels(people, pids, atoms):
    return np.array([[queries.holds(people[p], k, v) for k, v in atoms] for p in pids], np.float32)


def train_heads(x, y, epochs=300, wd=1e-3):
    torch.manual_seed(0)
    x, y = torch.tensor(x), torch.tensor(y)
    lin = nn.Linear(x.shape[1], y.shape[1])
    pos = y.mean(0).clamp(1e-3, 1 - 1e-3)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(epochs):
        loss = F.binary_cross_entropy_with_logits(lin(x), y, pos_weight=(1 - pos) / pos)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return lin


# --- adapter -------------------------------------------------------------------------------------------------------
class Adapter(nn.Module):
    """x + MLP(x), renormalised; starts as the identity so training begins from zero-shot behaviour."""

    def __init__(self, d, hidden=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.scale = nn.Parameter(torch.tensor(10.0).log())
        self.bias = nn.Parameter(torch.tensor(-5.0))

    def forward(self, x):
        return F.normalize(x + self.mlp(x), dim=-1)


def train_adapter(img, img_pids, caps, cap_feat, people, epochs=30, bs=512, n_cap=512, lr=1e-3, seed=0):
    """Sigmoid loss: caption c is a positive for image i iff every attribute in c holds for i's person."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pid_list = sorted(set(img_pids.tolist()))
    pid_ix = {p: k for k, p in enumerate(pid_list)}
    cap_q = [q for _, q, _ in caps]
    # relevance table: (n_people, n_captions), computed once
    R = torch.tensor([[queries.relevant(people[p], q) for q in cap_q] for p in pid_list], dtype=torch.float32)
    x = torch.tensor(img)
    t = torch.tensor(cap_feat)
    ip = torch.tensor([pid_ix[p] for p in img_pids.tolist()])
    model = Adapter(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.tensor(rng.permutation(len(x)))
        for b in range(0, len(x), bs):
            i = perm[b:b + bs]
            c = torch.tensor(rng.choice(len(t), n_cap, replace=False))
            logits = model(x[i]) @ t[c].T * model.scale.exp() + model.bias
            loss = F.binary_cross_entropy_with_logits(logits, R[ip[i, None], c], reduction="sum") / len(i)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def run_model(name, people, qs):
    d = os.path.join(ROOT, "outputs", "clip", name)
    tr, te = np.load(os.path.join(d, "img_train.npz")), np.load(os.path.join(d, "img_test.npz"))
    tz = np.load(os.path.join(d, "text.npz"))
    text = dict(zip(tz["texts"].tolist(), norm(tz["feats"])))
    xtr, xte = norm(tr["feats"]), norm(te["feats"])
    pids, cams = te["pids"], te["cams"]
    for split, data in (("train", tr), ("test", te)):
        if set(data["pids"]) != set(people[split]):
            raise ValueError(f"{name} has incomplete {split} identity coverage")
    tfe, tpid = tracks(xte, pids, cams)
    res = {}

    def zs(feats, phrasing="A"):
        return lambda q: feats @ text[queries.render(q, phrasing)]

    res["zero-shot"] = dict(crops=evaluate(zs(xte), qs, people["test"], pids),
                            tracks=evaluate(zs(tfe), qs, people["test"], tpid))
    res["zero-shot, training wording (B)"] = dict(crops=evaluate(zs(xte, "B"), qs, people["test"], pids))
    cc = os.path.join(d, "img_test_centercrop.npz")
    if os.path.exists(cc):
        res["zero-shot, standard center crop"] = dict(crops=evaluate(zs(norm(np.load(cc)["feats"])), qs, people["test"], pids))

    # attribute heads, structured query
    atoms = queries.atoms()
    heads = train_heads(xtr, atom_labels(people["train"], tr["pids"], atoms))
    col = {a: k for k, a in enumerate(atoms)}

    def structured(feats):
        with torch.no_grad():
            lp = F.logsigmoid(heads(torch.tensor(feats))).numpy()
        return lambda q: lp[:, [col[c] for c in q]].sum(1)
    res["attribute heads (structured query)"] = dict(crops=evaluate(structured(xte), qs, people["test"], pids),
                                                     tracks=evaluate(structured(tfe), qs, people["test"], tpid))

    # adapter (phrasing-B captions of train people), queried in phrasing A
    caps = queries.train_captions(people["train"])
    cap_feat = np.stack([text[c] for _, _, c in caps])
    ad = train_adapter(xtr, tr["pids"], caps, cap_feat, people["train"])
    torch.save(ad.state_dict(), os.path.join(d, "adapter.pt"))
    torch.save(heads.state_dict(), os.path.join(d, "heads.pt"))
    with torch.no_grad():
        ate = ad(torch.tensor(xte)).numpy()
        atr = ad(torch.tensor(tfe)).numpy()
    res["adapter (text query)"] = dict(crops=evaluate(zs(ate), qs, people["test"], pids),
                                       tracks=evaluate(zs(atr), qs, people["test"], tpid))
    res["adapter, training wording (B)"] = dict(crops=evaluate(zs(ate, "B"), qs, people["test"], pids))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    people = attributes.load(ATTRS)
    qs = queries.test_queries(people["test"])
    allres = {}
    for m in a.models:
        allres[m] = run_model(m, people, qs)
        for meth, r in allres[m].items():
            c = r["crops"]["all"]
            print(f"{m} | {meth} | mAP {c['AP']:.3f} P@10 {c['P10']:.3f} hit@10 {c['hit10']:.3f}", flush=True)
    os.makedirs(os.path.join(ROOT, "docs", "results"), exist_ok=True)
    with open(os.path.join(ROOT, "docs", "results", "text_search_m4.json"), "w") as out:
        json.dump(dict(n_queries=len(qs), results=allres), out, indent=1, allow_nan=False)
        out.write("\n")
    write_report(allres, qs)


def write_report(allres, qs):
    fams = list(dict.fromkeys(f for f, _ in qs))
    any_r = next(iter(next(iter(allres.values())).values()))["crops"]
    L = ["# M4: natural-language person search (Market-1501 attributes)", "",
         f"{len(qs)} generated queries over 750 held-out Market-1501 identities. A crop is relevant if its "
         "identity has all requested attributes. Results are macro averages across queries.", "",
         "Proxy tracks pool normalized features per identity and camera. These groups use ground-truth labels. "
         "P@10 is the fraction of relevant crops in the first ten. Hit@10 counts queries with at least one such crop.", "",
         "The adapter trains on phrasing B. The primary text results use phrasing A. Attribute heads receive "
         "structured constraints directly. The center-crop comparison uses CLIP B/16 only.", "",
         "| model | method | mAP | P@10 | hit@10 | mAP, proxy tracks |", "|---|---|---:|---:|---:|---:|",
         f"| – | random expectation | – | {any_r['all']['prevalence']:.3f} | – | – |"]
    for m, res in allres.items():
        for meth, r in res.items():
            c = r["crops"]["all"]
            t = r.get("tracks", {}).get("all", {}).get("AP")
            L.append(f"| {m.split('__')[-1]} | {meth} | {c['AP']:.3f} | {c['P10']:.3f} | {c['hit10']:.3f} | "
                     f"{f'{t:.3f}' if t is not None else '–'} |")
    L += ["", "mAP per query family (crops):", "",
          "| model | method | " + " | ".join(f"{f} ({sum(1 for g, _ in qs if g == f)})" for f in fams) + " |",
          "|---|---|" + "---:|" * len(fams),
          "| – | relevant fraction | " + " | ".join(f"{any_r[f]['prevalence']:.3f}" for f in fams) + " |"]
    for m, res in allres.items():
        for meth in ("zero-shot", "attribute heads (structured query)", "adapter (text query)"):
            c = res[meth]["crops"]
            L.append(f"| {m.split('__')[-1]} | {meth} | " + " | ".join(f"{c[f]['AP']:.3f}" for f in fams) + " |")
    open(os.path.join(ROOT, "docs", "results", "text_search_m4.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
