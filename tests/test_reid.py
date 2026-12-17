import numpy as np
import torch

from personsearch.reid.evaluate import evaluate
from personsearch.reid.losses import batch_hard_triplet
from personsearch.reid.market import NAME
from personsearch.reid.model import ReIDNet
from personsearch.reid.sampler import PKSampler


def test_filename_parse():
    m = NAME.match("0002_c1s1_000451_03.jpg")
    assert m.group(1) == "0002" and m.group(2) == "1"
    assert NAME.match("-1_c3s2_000150_01.jpg").group(1) == "-1"
    assert NAME.match("1488_c1s6_023021_00.jpg.jpg").group(1) == "1488"      # real files in the release
    assert NAME.match("Thumbs.db") is None


def test_pk_batches():
    pids = [p for p in range(10) for _ in range(3 + p % 4)]
    s = PKSampler(pids, p=4, k=2)
    idx = list(s)
    assert len(idx) % 8 == 0 and len(idx) > 0
    for b in range(0, len(idx), 8):
        batch = [pids[i] for i in idx[b:b + 8]]
        assert len(set(batch)) == 4 and all(batch.count(p) == 2 for p in set(batch))


def test_eval_excludes_same_camera_and_computes_map():
    q = np.array([[1.0, 0.0]])
    g = np.array([[1.0, 0.0], [0.9, 0.436], [0.0, 1.0]])
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    # gallery 0: same person, SAME camera -> ignored; gallery 1: same person other camera; gallery 2: other person
    r = evaluate(q, g, [5], [5, 5, 7], [1], [1, 2, 3])
    assert r["rank1"] == 1.0 and r["mAP"] == 1.0
    r = evaluate(q, g, [5], [5, 7, 5], [1], [1, 2, 3])          # the true match is now ranked last
    assert r["rank1"] == 0.0 and abs(r["mAP"] - 0.5) < 1e-9


def test_triplet_zero_when_well_separated():
    f = torch.tensor([[0.0, 0], [0, 0.1], [10, 0], [10, 0.1]])
    p = torch.tensor([0, 0, 1, 1])
    assert batch_hard_triplet(f, p).item() == 0.0
    assert batch_hard_triplet(f, torch.tensor([0, 1, 0, 1])).item() > 0


def test_model_shapes_and_stride():
    m = ReIDNet("resnet18", num_classes=5, pretrained=False)
    x = torch.randn(4, 3, 256, 128)
    m.train()
    f, logits = m(x)
    assert f.shape == (4, 512) and logits.shape == (4, 5)
    assert m.body(x).shape[-2:] == (16, 8)                         # last stride 1
    e = m.embed(x)
    assert torch.allclose(e.norm(dim=1), torch.ones(4), atol=1e-5)
