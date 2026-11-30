"""
FRANQ (Fadeeva et al., arXiv 2505.21072) как бейзлайн на нашем стенде и
сравнение с нашими сигналами. Компоненты считает dump_assembly/franq.py
(sidecar franq_features.jsonl); здесь — формула, калибровка и оценка.

Формула и калибровка — точная копия rag_uncertainty/sequence_level/
calculators/supervised/franq.py:
  P(true) = p·P(true|faithful) + (1 − p)·P(true|unfaithful),  p = AlignScore;
  «без калибровки» — UE переводится в вероятность фиксированной функцией
  (CONFIDENCE_FUNCTIONS авторов);
  «калибровка» — изотоническая регрессия UE → P(ошибка) на всём train;
  «калибровка по условию» (основной метод статьи) — отдельная изотоника на
  faithful-части train (AlignScore ≥ 0.5) для P(true|faithful) и на
  unfaithful-части для P(true|unfaithful);
  «T=0.5» — p заменяется на индикатор AlignScore > 0.5.

Композиции (зафиксированы до просмотра результатов):
  статья     — SE | EigV        (Sec. 2.2 статьи v5: UQ_faith = Semantic Entropy,
                                 UQ_unfaith = Sum of Eigenvalues; лучшая пара в Fig. 2b)
  код        — EigV | LexSim    (значения по умолчанию run_train.py в sequence_level)
  claim-конфиг — MaxNLI-ccp | ParametricProb  (умолчание FRANQ для long-form)
  подбор пары — лучшая пара из 8×8 компонентов по 5-fold CV на train (dev) —
                честный «настроенный» FRANQ
  XGBoost (FRANQ features) — бустинг на AlignScore + SE + EigV (бейзлайн статьи)
Train — наш dev (как у всех наших подгоняемых методов), test — наш test.
Дополнительно «статья, 200 вопросов на источник» — протокол статьи (Sec. 3.2:
200 train-вопросов на датасет), train — случайные 200 dev-вопросов каждого источника.

Метрики на test: AUROC, PR-AUC (ошибка — положительный класс) и PRR с
отказом до 50% (как PredictionRejectionAreaNormalized(0.5) у авторов).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from . import baselines, bootstrap, metrics, synthesis

P_FAITH = "franq_alignscore"
COMPONENTS = ["franq_se", "franq_eigv", "franq_degmat", "franq_lexsim", "franq_msp", "franq_maxnli_ccp",
              "franq_paramprob", baselines.RULER]
NAMES = {"franq_se": "SE", "franq_eigv": "EigV", "franq_degmat": "DegMat", "franq_lexsim": "LexSim",
         "franq_msp": "MSP", "franq_maxnli_ccp": "MaxNLI-ccp", "franq_paramprob": "ParametricProb",
         baselines.RULER: "NLL/токен"}
# CONFIDENCE_FUNCTIONS из franq.py авторов (для варианта без калибровки)
CONFIDENCE = {
    "franq_maxnli_ccp": lambda x: -x,
    "franq_paramprob": lambda x: np.exp(-x),
    "franq_eigv": lambda x: np.exp(-x),
    "franq_lexsim": lambda x: -x,
    "franq_degmat": lambda x: 1 - x,
    "franq_msp": lambda x: np.exp(-x),
    "franq_se": lambda x: np.exp(-(x + 5)),
}
FIXED = [
    # (имя, ue_faith, ue_unfaith, калибровка, порог)
    ("FRANQ статья: SE|EigV, калибр. по условию", "franq_se", "franq_eigv", "conditioned", None),
    ("FRANQ статья: SE|EigV, калибр.", "franq_se", "franq_eigv", "independent", None),
    ("FRANQ статья: SE|EigV, без калибр.", "franq_se", "franq_eigv", "no", None),
    ("FRANQ статья: SE|EigV, калибр. по условию, T=0.5", "franq_se", "franq_eigv", "conditioned", 0.5),
    ("FRANQ код: EigV|LexSim, калибр. по условию", "franq_eigv", "franq_lexsim", "conditioned", None),
    ("FRANQ claim-конфиг: MaxNLI|ParamProb, калибр. по условию", "franq_maxnli_ccp", "franq_paramprob",
     "conditioned", None),
]
MAIN = FIXED[0][0]
# наши сигналы для сравнения: базы, лучшие одиночные (C11) и ансамбли
OURS_SINGLE = [baselines.RULER, "p_true_rag", "tad", "sre_entropy_all", "ats_max_nll", "ats_nll", "ncp_q_cross",
               "ctx_sufficiency", "selfcheck_nli_rag", "intrygue_mean_k5"]


class Franq:
    def __init__(self, ue_faith: str, ue_unfaith: str, calibration: str = "conditioned",
                 thrs: float | None = None):
        assert calibration in ("no", "independent", "conditioned")
        self.f, self.u, self.cal, self.thrs = ue_faith, ue_unfaith, calibration, thrs

    def fit(self, p: np.ndarray, uf: np.ndarray, uu: np.ndarray, err: np.ndarray) -> "Franq":
        if self.cal == "no":
            return self
        unfaithful = p < 0.5
        mf = ~unfaithful if self.cal == "conditioned" else np.ones_like(unfaithful)
        mu = unfaithful if self.cal == "conditioned" else np.ones_like(unfaithful)
        self.iso_f = IsotonicRegression(out_of_bounds="clip").fit(uf[mf], err[mf])
        self.iso_u = IsotonicRegression(out_of_bounds="clip").fit(uu[mu], err[mu])
        return self

    def risk(self, p: np.ndarray, uf: np.ndarray, uu: np.ndarray) -> np.ndarray:
        """P(ошибка) = 1 − P(true)."""
        pf = (p > self.thrs).astype(float) if self.thrs is not None else p
        if self.cal == "no":
            tf, tu = CONFIDENCE[self.f](uf), CONFIDENCE[self.u](uu)
        else:
            tf, tu = 1 - self.iso_f.predict(uf), 1 - self.iso_u.predict(uu)
        return 1 - (pf * tf + (1 - pf) * tu)


def prr50(risk: np.ndarray, label: np.ndarray, max_rejection: float = 0.5) -> float:
    """PredictionRejectionAreaNormalized(0.5) авторов: средняя точность среди
    оставленных при отказе от 0 до 50% самых рискованных, нормированная между
    случайным и оракульным ранжированием."""
    acc = np.asarray(label, dtype=float)
    order, oracle = np.argsort(risk, kind="stable"), np.argsort(-acc, kind="stable")
    n = len(acc)
    accs = [acc[order[:n - k]].mean() for k in range(int(max_rejection * n))]
    oracles = [acc[oracle[:n - k]].mean() for k in range(int(max_rejection * n))]
    rnd = acc.mean()
    den = np.mean(oracles) - rnd
    return float((np.mean(accs) - rnd) / den) if den > 0 else float("nan")


def scores(risk: np.ndarray, label: np.ndarray) -> dict:
    return {"auroc": metrics.auroc(risk, label), "prauc": float(average_precision_score(1 - label, risk)),
            "prr": prr50(risk, label)}


def _cv_auc(cfg: tuple, x: dict, err: np.ndarray, seed: int = 0) -> float:
    """AUROC пары компонентов по 5-fold CV внутри train (для подбора пары)."""
    f, u = cfg
    out = np.zeros(len(err))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(err, err):
        m = Franq(f, u).fit(x[P_FAITH][tr], x[f][tr], x[u][tr], err[tr])
        out[te] = m.risk(x[P_FAITH][te], x[f][te], x[u][te])
    return metrics.auroc(out, 1 - err)


def franq_report(table: dict[str, np.ndarray], risk: dict[str, np.ndarray], labels: np.ndarray, aux: dict,
                 n_boot: int = 1000, seed: int = 0) -> dict:
    """table — сырые значения сигналов (FRANQ нужны в исходной шкале), risk —
    риск-ориентированные (для наших сигналов). Train = dev, оценка = test."""
    if P_FAITH not in table:
        return {"missing": "нет franq_features.jsonl в --sidecar"}
    # компонент, не посчитанный вовсе (например ParametricProb при --no-paramprob), выпадает целиком
    comps = [c for c in COMPONENTS if c in table and not np.isnan(table[c]).all()]
    ok = (aux["form"] == "short") & (labels >= 0) & ~np.isnan(table[P_FAITH])
    for c in comps:
        ok &= ~np.isnan(table[c])
    dev, test = ok & (aux["split"] == "dev"), ok & (aux["split"] == "test")
    err = (1 - labels).astype(float)
    x = {c: table[c] for c in comps + [P_FAITH]}
    lab_t = labels[test]
    res: dict = {"n_dev": int(dev.sum()), "n_test": int(test.sum()), "rows": {}, "risk_test": {}}

    def add(name, r_test, kind):
        res["rows"][name] = {**scores(r_test, lab_t), "kind": kind}
        res["risk_test"][name] = r_test

    for name, f, u, cal, thrs in FIXED:
        if f in x and u in x:
            m = Franq(f, u, cal, thrs).fit(x[P_FAITH][dev], x[f][dev], x[u][dev], err[dev])
            add(name, m.risk(x[P_FAITH][test], x[f][test], x[u][test]), "franq")
    # протокол статьи: 200 train-вопросов на источник
    rng = np.random.default_rng(seed)
    idx200 = np.concatenate([rng.permutation(np.where(dev & (aux["source"] == s))[0])[:200]
                             for s in np.unique(aux["source"][dev])])
    m = Franq("franq_se", "franq_eigv").fit(x[P_FAITH][idx200], x["franq_se"][idx200], x["franq_eigv"][idx200],
                                            err[idx200])
    add(f"FRANQ статья: SE|EigV, калибр. по условию, train 200/источник ({len(idx200)})",
        m.risk(x[P_FAITH][test], x["franq_se"][test], x["franq_eigv"][test]), "franq")
    # подбор пары по CV на dev
    xd = {c: v[dev] for c, v in x.items()}
    grid = {(f, u): _cv_auc((f, u), xd, err[dev], seed) for f in comps for u in comps}
    best = max(grid, key=grid.get)
    m = Franq(*best).fit(x[P_FAITH][dev], x[best[0]][dev], x[best[1]][dev], err[dev])
    add(f"FRANQ подбор пары на dev: {NAMES[best[0]]}|{NAMES[best[1]]}, калибр. по условию",
        m.risk(x[P_FAITH][test], x[best[0]][test], x[best[1]][test]), "franq")
    res["grid_top"] = sorted(((NAMES[f], NAMES[u], a) for (f, u), a in grid.items()), key=lambda t: -t[2])[:5]
    # XGBoost (FRANQ features) — бустинг вместо xgboost (без лишней зависимости)
    from sklearn.ensemble import HistGradientBoostingClassifier
    feats = [P_FAITH, "franq_se", "franq_eigv"]
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    gb.fit(np.column_stack([x[c][dev] for c in feats]), err[dev].astype(int))
    add("XGBoost-аналог (FRANQ features: AlignScore, SE, EigV)",
        gb.predict_proba(np.column_stack([x[c][test] for c in feats]))[:, 1], "franq")
    for c in [P_FAITH] + comps:  # компоненты по отдельности (AlignScore — уверенность)
        if c != baselines.RULER:
            add(f"компонент {NAMES.get(c, 'AlignScore')}", -x[c][test] if c == P_FAITH else x[c][test], "component")

    # наши: одиночные сигналы и ансамбли dev→test (те же наборы, что в синтезе)
    for s in OURS_SINGLE:
        if s in risk and not np.isnan(risk[s][test]).any():
            add(f"наш: {s}", risk[s][test], "ours")
    ours_pool = sorted(n for n, v in risk.items() if not n.startswith("franq_") and n not in synthesis.EXCLUDE_FROM_POOL
                       and not np.isnan(v[dev | test]).any() and np.std(v[dev]) > 0)
    for name, cols in [("наш ансамбль D (зафиксирован заранее)", synthesis.SETS["D: C+конфликт знаний"]),
                       (f"наш ансамбль E: все наши сигналы ({len(ours_pool)})", ours_pool),
                       ("наш ансамбль E + компоненты FRANQ", ours_pool + [P_FAITH] + [c for c in comps
                                                                                   if c.startswith("franq_")])]:
        cols = [c for c in cols if c in risk]
        model = synthesis.model().fit(np.column_stack([risk[c][dev] for c in cols]), err[dev].astype(int))
        add(name, model.predict_proba(np.column_stack([risk[c][test] for c in cols]))[:, 1], "ours")

    # парный bootstrap: наши против основного FRANQ и против лучшего варианта FRANQ
    franq_rows = {k: v for k, v in res["rows"].items() if v["kind"] == "franq"}
    best_franq = max(franq_rows, key=lambda k: franq_rows[k]["auroc"])
    res["main"], res["best_franq"] = MAIN, best_franq
    for k, v in res["rows"].items():
        if v["kind"] != "ours":
            continue
        for ref, key in ((MAIN, "vs_main"), (best_franq, "vs_best")):
            bs = bootstrap.paired_bootstrap(res["risk_test"][k], res["risk_test"][ref], lab_t, metrics.auroc,
                                            n_boot=n_boot, seed=seed)
            v[key] = (bs["point_diff"], bs["ci_low"], bs["ci_high"])
    del res["risk_test"]
    return res


def print_franq(target: str, res: dict) -> None:
    print(f"\n=== FRANQ против наших сигналов, target={target} (train = dev, оценка на test) ===")
    if "missing" in res:
        print(f"  {res['missing']}")
        return
    print(f"  dev {res['n_dev']} -> test {res['n_test']}; метрики на test: AUROC, PR-AUC (ошибка — положит. класс), "
          f"PRR@50% (как у авторов)")
    print("  подбор пары на dev (5-fold CV AUROC), топ-5: "
          + "; ".join(f"{f}|{u} {a:.3f}" for f, u, a in res["grid_top"]))
    for kind, title in (("franq", "FRANQ"), ("component", "компоненты FRANQ по отдельности"), ("ours", "наши")):
        print(f"  -- {title}")
        rows = sorted(((k, v) for k, v in res["rows"].items() if v["kind"] == kind), key=lambda kv: -kv[1]["auroc"])
        for k, v in rows:
            line = f"    {k:66s} AUROC={v['auroc']:.3f}  PR-AUC={v['prauc']:.3f}  PRR={v['prr']:.3f}"
            for key, lbl in (("vs_main", "к FRANQ статьи"), ("vs_best", "к лучшему FRANQ")):
                if key in v:
                    d, lo, hi = v[key]
                    line += f"  Δ {lbl}={d:+.3f} [{lo:+.3f},{hi:+.3f}]"
            print(line)
    print(f"  основной FRANQ (зафиксирован заранее): {res['main']}; лучший из вариантов FRANQ по test-AUROC "
          f"(выбор по test — оптимистично для FRANQ): {res['best_franq']}")
