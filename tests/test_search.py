import numpy as np

from personsearch.search.attributes import Person
from personsearch.search import queries as Q


def person(**kw):
    base = dict(pid=1, gender="female", hair="long", sleeve="short", lower_length="short", lower_type="dress",
                hat=False, backpack=True, bag=False, handbag=False, age="teenager",
                up=frozenset({"red"}), down=frozenset({"black"}))
    base.update(kw)
    return Person(**base)


def test_relevance_needs_every_constraint():
    p = person()
    assert Q.relevant(p, (("gender", "female"), ("up", "red"), ("backpack", True)))
    assert not Q.relevant(p, (("gender", "female"), ("up", "blue")))
    assert not Q.relevant(p, (("hat", True),))


def test_two_phrasings_share_no_template_words():
    q = (("gender", "female"), ("up", "red"), ("down", "black"), ("backpack", True))
    a, b = Q.render(q, "A"), Q.render(q, "B")
    assert a == "a photo of a woman in a red top wearing black bottoms carrying a backpack"
    assert b == "female pedestrian, red shirt, black lower-body clothes, with a rucksack"
    shared = set(a.split()) & set(b.split()) - {"red", "black", "a"}
    assert not shared


def test_train_captions_are_true_for_their_person():
    people = {1: person(), 2: person(pid=2, gender="male", up=frozenset({"blue"}), backpack=False, hat=True)}
    for pid, q, text in Q.train_captions(people, per_person=50):
        assert Q.relevant(people[pid], q) and text == Q.render(q, "B")


def test_test_queries_respect_min_relevant():
    people = {i: person(pid=i) for i in range(3)} | {9: person(pid=9, up=frozenset({"green"}))}
    qs = Q.test_queries(people, min_relevant=3)
    assert all(sum(Q.relevant(p, q) for p in people.values()) >= 3 for _, q in qs)
    assert not any(("up", "green") in q for _, q in qs)


def test_ranking_metrics():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        "ets", os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_text_search.py"))
    ets = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ets)
    ap, p10, h10 = ets.ranking_metrics(np.array([0.9, 0.8, 0.1]), np.array([False, True, True]))
    assert abs(ap - (1 / 2 + 2 / 3) / 2) < 1e-9 and h10 == 1.0


def test_evaluate_preserves_repeated_identity_weights(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_text_search import evaluate

    people = {1: person(), 2: person(pid=2, up=frozenset({"blue"}))}
    qs = [("color", (("up", "red"),))]
    result = evaluate(lambda q: np.array([1., 3., 2.]), qs, people, np.array([2, 1, 1]))
    assert result["all"]["AP"] == 1
    assert result["color"]["prevalence"] == 2 / 3


def test_proxy_tracks_pool_by_identity_and_camera(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_text_search import tracks

    vectors, ids = tracks(np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.]]),
                          np.array([1, 1, 1, 2]), np.array([2, 2, 3, 2]))
    assert ids.tolist() == [1, 1, 2]
    np.testing.assert_allclose(vectors, [[2**-.5, 2**-.5], [0., 1.], [1., 0.]], atol=1e-6)
