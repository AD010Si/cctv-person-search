import numpy as np

from personsearch.mot import prepare
from personsearch.tracking.metrics import combine, evaluate


def gt_row(f, i, x, cls=1, flag=1):
    return [f, i, x, 0, x + 10, 20, flag, cls, 1.0]


def test_distractor_matches_are_not_false_positives():
    gt = np.array([gt_row(1, 1, 0), gt_row(1, 2, 100, cls=7), gt_row(1, 3, 200, flag=0)], float)
    hyp = [[1, 5, 0, 0, 10, 20], [1, 6, 100, 0, 110, 20], [1, 7, 400, 0, 410, 20]]
    g, h = prepare(gt, hyp)
    assert g[:, 1].tolist() == [1]                                    # only the considered pedestrian
    assert sorted(h[:, 1].tolist()) == [5, 7]                         # box on the static person dropped
    r = evaluate(g, h)
    assert r["FP"] == 1 and r["FN"] == 0 and r["TP"] == 1


def test_frames_filter():
    gt = np.array([gt_row(1, 1, 0), gt_row(2, 1, 0)], float)
    g, h = prepare(gt, [[1, 1, 0, 0, 10, 20], [2, 1, 0, 0, 10, 20]], frames={2})
    assert g[:, 0].tolist() == [2] and h[:, 0].tolist() == [2]


def test_combine_pools_counts():
    a = dict(FP=1, FN=2, IDSW=0, IDTP=7.0, num_gt=10, num_hyp=8, TP=8, GT_tracks=2, tracks=2)
    b = dict(FP=0, FN=0, IDSW=1, IDTP=10.0, num_gt=10, num_hyp=10, TP=10, GT_tracks=1, tracks=2)
    s = combine([a, b])
    assert abs(s["MOTA"] - (1 - 4 / 20)) < 1e-9 and abs(s["IDF1"] - 2 * 17 / 38) < 1e-9


def test_id_switch_counted():
    gt = np.array([[f, 1, 0, 0, 10, 20] for f in (1, 2, 3)], float)
    hyp = np.array([[1, 1, 0, 0, 10, 20], [2, 2, 0, 0, 10, 20], [3, 2, 0, 0, 10, 20]], float)
    r = evaluate(gt, hyp)
    assert r["IDSW"] == 1 and abs(r["MOTA"] - 2 / 3) < 1e-9
