"""Small, balanced M4 zero-shot benchmark for CPU-only machines."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from clip_features import image_feats, market, text_feats
from eval_text_search import ATTRS, ROOT, attributes, evaluate, norm, queries


def main():
    name = "openai/clip-vit-base-patch16"
    people = attributes.load(ATTRS)["test"]
    gallery = defaultdict(list)
    for item in market.parse_dir(Path(ROOT) / "data/market/Market-1501-v15.09.15/bounding_box_test"):
        if item.pid in people:
            gallery[item.pid].append(item.path)
    if set(gallery) != set(people):
        raise ValueError("Expected at least one gallery crop per labelled test identity")
    ids = sorted(gallery)
    paths = [gallery[p][len(gallery[p]) // 2] for p in ids]
    qs = queries.test_queries(people)
    model = AutoModel.from_pretrained(name).eval()
    proc = AutoProcessor.from_pretrained(name)
    cpu = torch.device("cpu")
    text = norm(text_feats(model, proc, [queries.render(q) for _, q in qs], cpu, False, bs=32))
    vectors = norm(image_feats(model, proc, paths, cpu, bs=16))
    scores = dict(zip([q for _, q in qs], text @ vectors.T))
    results = evaluate(scores.get, qs, people, ids)
    report = dict(model=name, protocol="One middle crop per test identity in filename order, padded, zero-shot",
                  images=len(paths), queries=len(qs), results=results)
    path = Path(ROOT) / "docs/results/text_search_cpu.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(results["all"])


if __name__ == "__main__":
    main()
