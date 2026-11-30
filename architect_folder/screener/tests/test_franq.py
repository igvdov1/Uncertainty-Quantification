"""FRANQ-бейзлайн: формулы компонентов (как в LM-Polygraph), калибровка, PRR авторов, отчёт."""
from __future__ import annotations

import numpy as np
import pytest

from dump_assembly import franq as fq
from screener import franq, run_screener, synthetic


def test_semantic_classes_and_entropy():
    # 0~1 (взаимное entailment), 2 отдельно
    ent = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]], dtype=bool)
    cls = fq.semantic_classes(ent)
    assert cls == [0, 0, 1]
    ll = [np.log(0.4), np.log(0.4), np.log(0.2)]
    # класс 0: log(0.8), класс 1: log(0.2); SE = −mean(log .8, log .8, log .2)
    assert fq.semantic_entropy(cls, ll) == pytest.approx(-(2 * np.log(0.8) + np.log(0.2)) / 3)


def test_eigv_and_degmat_extremes():
    same = np.ones((4, 4))
    diff = np.eye(4)
    assert fq.eig_val_laplacian(same) == pytest.approx(1.0)    # один смысловой класс
    assert fq.eig_val_laplacian(diff) == pytest.approx(4.0)    # четыре класса
    assert fq.deg_mat(same) == pytest.approx(0.0) and fq.deg_mat(diff) == pytest.approx(0.75)


def test_lexsim_and_maxnli():
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    assert fq.lexical_similarity(["Paris", "Paris", "Paris"], sc) == pytest.approx(-1.0)
    assert fq.max_nli_ccp([{"entail": .2, "contra": .2}, {"entail": .9, "contra": .1}]) == pytest.approx(-0.9)


def _authors_prr(estimator, target, max_rejection=0.5):
    """PredictionRejectionAreaNormalized(0.5) из rag_uncertainty (target = 1 — ошибка)."""
    target = 1 - np.asarray(target, dtype=float)
    ue = np.array(estimator)
    ue_argsort, target_argsort = np.argsort(ue), np.argsort(target)[::-1]
    accs, oracle = [], []
    for k in range(int(max_rejection * len(ue))):
        accs.append(target[ue_argsort[:len(ue) - k]].mean())
        oracle.append(target[target_argsort[:len(ue) - k]].mean())
    rnd = target.mean()
    return (np.mean(accs) - rnd) / (np.mean(oracle) - rnd)


def test_prr_matches_authors():
    rng = np.random.default_rng(0)
    label = rng.integers(0, 2, 300)
    risk = (1 - label) + rng.normal(0, 1, 300)
    assert franq.prr50(risk, label) == pytest.approx(_authors_prr(risk, 1 - label))


def test_franq_conditioned_calibration_uses_its_half():
    # faithful-часть: ошибки растут с uf; unfaithful-часть: uf не влияет, ошибки растут с uu
    p = np.array([.9] * 6 + [.1] * 6)
    uf = np.array([0, 1, 2, 3, 4, 5] * 2, dtype=float)
    uu = np.array([5, 4, 3, 2, 1, 0] * 2, dtype=float)
    err = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=float)
    m = franq.Franq("franq_se", "franq_eigv", "conditioned").fit(p, uf, uu, err)
    r = m.risk(p, uf, uu)
    assert r[:3].max() < r[3:6].min() and r[9:].max() < r[6:9].min()
    # без калибровки: P(true) = p·exp(−(uf+5)) + (1−p)·exp(−uu)
    m0 = franq.Franq("franq_se", "franq_eigv", "no")
    assert m0.risk(np.array([.5]), np.array([0.]), np.array([0.]))[0] == pytest.approx(
        1 - (.5 * np.exp(-5) + .5 * 1.0))


def test_franq_report_on_synthetic():
    recs = synthetic.generate_synthetic_dataset(n=300, seed=1)
    for i, r in enumerate(recs):
        r["split"] = "dev" if i % 2 else "test"
        r["source"] = ["nq", "popqa", "triviaqa", "webq"][i % 4]
    res = run_screener.run(recs, n_boot=50, seed=0, franq_cmp=True)["franq"]["factual"]
    rows = res["rows"]
    assert franq.MAIN in rows and any(k.startswith("FRANQ подбор пары") for k in rows)
    assert any(k.startswith("наш ансамбль D") for k in rows)
    assert all(0 <= v["auroc"] <= 1 for v in rows.values())
    assert "vs_main" in rows["наш: len_norm_rag"]


def test_franq_report_without_paramprob():
    recs = synthetic.generate_synthetic_dataset(n=200, seed=2)
    for i, r in enumerate(recs):
        r["split"] = "dev" if i % 2 else "test"
        r["derived"]["signals"]["franq_paramprob"] = float("nan")
    rows = run_screener.run(recs, n_boot=20, seed=0, franq_cmp=True)["franq"]["factual"]["rows"]
    assert franq.MAIN in rows and not any("ParamProb" in k for k in rows)
