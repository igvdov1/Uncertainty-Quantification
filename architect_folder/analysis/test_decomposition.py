import numpy as np

from analysis.decomposition import Decomposition, build_text_features, equiv, passage_hits, true_cause


def _rec(rag, cb, passages, gold, golden=None):
    return {"rag": rag, "cb": cb, "passages": passages, "gold": gold,
            "golden": golden or [False] * len(passages)}


def test_equiv_symmetric_and_semantic():
    assert equiv("Barack Obama", "Obama")
    assert equiv("Obama", "Barack Obama")
    assert not equiv("Paris", "London")


def test_passage_hits_word_boundaries():
    ps = ["He was born in Parisville.", "The capital is Paris, France."]
    assert passage_hits("Paris", ps) == [1]
    assert passage_hits("unknown", ps) == []


def test_routes():
    ps = ["Lyon is a city in France.", "Paris is the capital."]
    assert build_text_features(_rec("Paris", "Paris", ps, ["Paris"]))["route"] == "a"
    assert build_text_features(_rec("Lyon", "Paris", ps, ["Paris"]))["route"] == "b"
    assert build_text_features(_rec("Nice", "Paris", ps, ["Paris"]))["route"] == "n"
    f = build_text_features(_rec("Paris", "unknown", ps, ["Paris"]))
    assert f["route"] == "b" and f["cb_refusal"] and f["cb_correct"] == 0


def test_true_cause():
    F = {"correct": np.array([0, 0, 0, 0, 0, 1]), "route": np.array(list("aabbnb")),
         "golden_any": np.array([1, 0, 0, 1, 0, 1]), "cb_correct": np.array([0, 0, 1, 0, 0, 0])}
    assert [true_cause(F, i) for i in range(6)] == [0, 2, 1, 3, 4, -1]


def test_terms_sum_to_risk():
    rng = np.random.default_rng(0)
    n = 400
    F = {c: rng.normal(size=n) for c in __import__("analysis.decomposition", fromlist=["x"]).HEAD_M +
         __import__("analysis.decomposition", fromlist=["x"]).HEAD_C +
         __import__("analysis.decomposition", fromlist=["x"]).HEAD_EPS}
    F["route"] = rng.choice(list("abn"), n)
    F["cb_refusal"] = rng.random(n) < 0.1
    F["cb_correct"] = (rng.random(n) < 0.5).astype(int)
    F["golden_any"] = (rng.random(n) < 0.6).astype(int)
    F["correct"] = (rng.random(n) < 0.6).astype(int)
    idx = np.arange(n)
    p, terms, (M, C, E) = Decomposition().fit(F, idx).predict(F, idx)
    assert np.allclose(terms.sum(1), 1 - p)
    assert np.all(M[F["cb_refusal"]] == 0)
    assert np.all((p >= 0) & (p <= 1))
