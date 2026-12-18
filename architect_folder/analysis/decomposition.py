"""
C15: прототип разложения риска ошибки RAG-ответа на причины (CPU, без GPU).

Метод. Маршрут ответа наблюдается (без gold):
  a — согласие: RAG-ответ семантически эквивалентен closed-book ответу
      (v3-матчер в обе стороны, как в analysis_dec2026/semantic_strata.py);
  b — из пассажей: ответы различаются (или CB ответил unknown), RAG-ответ
      встречается хотя бы в одном пассаже;
  n — ниоткуда: остальное.
Три головы — логистические регрессии на своих сигналах, калибровка Платта
по out-of-fold предсказаниям dev (кросс-фиттинг 5 фолдов):
  M   = P(closed-book ответ верен)           метка: v3(CB-ответ, gold)
  C   = P(в пассажах есть верный ответ)      метка: golden_any (has_answer, DPR)
  eps = P(ошибка | верный ответ в пассажах)  метка: ошибка RAG-ответа, учится на golden_any=1
Gold и golden_any используются только как метки на dev, не как входы.

  P(верно) = a*M + b*C*(1-eps) + n*q,  q — доля верных на маршруте n по dev
  Риск = a(1-M)C            [память перебила пассажи]
       + b(1-C)M            [пассажи перебили память]
       + (a+b)(1-M)(1-C)    [ответа нет ни в памяти, ни в пассажах]
       + b*C*eps            [ошибка извлечения]
       + n(1-q)             [ответ ниоткуда]
  При CB-отказе M = 0 (модель без контекста ответа не знает).

Проверки: карта ошибок по фактическим меткам; AUROC против NLL, TAD, FRANQ,
плоской логрегрессии на тех же признаках и большого ансамбля; кривая обучения;
матрица «предсказанная причина × настоящая»; примеры для слайдов.

Запуск (из architect_folder/):
    python -m analysis.decomposition --dump ../c4_dump/dump_final.jsonl --keep ../c4_keep \
        --cache-dir ../screener_cache --out ../runner_folder/c15_decomposition
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dump_assembly.labeling import factuality_shortform_v3, normalize_answer_v3
from screener import bootstrap, metrics

SOURCES = ["nq", "popqa", "triviaqa", "webq"]
REFUSAL = "unknown"

# Входы голов (имена сигналов кэша скринера, уже в ориентации «риск»), плюс
# признаки, посчитанные здесь из текста (префикс x_). Только сигналы, которые
# есть и на dev, и на test (обучаемые сигналы скринера на dev = NaN), кроме tad —
# он считается здесь out-of-fold.
HEAD_M = ["len_norm_cb", "max_nll_cb", "mean_nll_cb", "p_true_cb", "p_true_raw_cb", "predictive_entropy_cb",
          "semantic_entropy_cb", "selfcheck_nli_cb", "lexical_entropy_cb", "mem_entropy_all", "answer_len_cb",
          "x_n_pass_cb"]
HEAD_C = ["qpp_nqc", "qpp_top1_tail", "top1_cos", "topk_spread", "ctx_sufficiency", "alignscore",
          "retriever_agree_top1", "retriever_agree_jaccard", "para_rank_stability_min", "x_n_pass_rag",
          "x_top_rank_rag"]
HEAD_EPS = ["tad", "ats_nll", "ats_max_nll", "len_norm_rag", "max_nll_rag", "intrygue_mean_k5", "attn_ctx_mean",
            "p_true_rag", "answer_len_rag"]
CAUSES = ["память перебила пассажи", "пассажи перебили память", "нет ни в памяти, ни в пассажах",
          "ошибка извлечения", "ответ ниоткуда"]
CAUSE_SHORT = ["mem>ctx", "ctx>mem", "nowhere", "extract", "no-source"]


# ------------------------------------------------------------------ текст ----
def equiv(a: str, b: str) -> bool:
    return bool(factuality_shortform_v3(a, [b]) or factuality_shortform_v3(b, [a]))


def is_refusal(a: str) -> bool:
    return normalize_answer_v3(a) == REFUSAL


def passage_hits(answer: str, passages: list[str]) -> list[int]:
    """Ранги (0..4) пассажей, где ответ встречается по границам слов (без gold)."""
    a = normalize_answer_v3(answer)
    if not a or a == REFUSAL:
        return []
    return [i for i, p in enumerate(passages) if f" {a} " in f" {normalize_answer_v3(p)} "]


def extract(dump: Path, questions: Path, cache: Path) -> dict:
    """Один проход по большому дампу -> маленький json: ответы, тексты пассажей, golden."""
    if cache.exists():
        return json.loads(cache.read_text())
    gold = {}
    with open(questions) as f:
        for line in f:
            r = json.loads(line)
            gold[r["qid"]] = r["gold_answers"]
    out = {}
    with open(dump) as f:
        for line in f:
            r = json.loads(line)
            out[r["qid"]] = {
                "question": r["question"], "source": r["source"], "split": r["split"],
                "rag": r["rag"]["answer"], "cb": r["closed_book"]["answer"],
                "passages": [p["text"] for p in r["passages"]],
                "golden": [bool(p["is_golden"]) for p in r["passages"]],
                "gold": gold[r["qid"]], "label_factual": int(r["label_factual"]),
            }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False))
    return out


def build_text_features(rec: dict) -> dict:
    rag, cb, ps = rec["rag"], rec["cb"], rec["passages"]
    cb_ref = is_refusal(cb)
    agree = (not cb_ref) and equiv(rag, cb)
    hits_rag, hits_cb = passage_hits(rag, ps), passage_hits(cb, ps)
    route = "a" if agree else ("b" if hits_rag else "n")
    return {
        "route": route, "cb_refusal": cb_ref,
        "cb_correct": 0 if cb_ref else factuality_shortform_v3(cb, rec["gold"]),
        "golden_any": int(any(rec["golden"])),
        "x_n_pass_rag": len(hits_rag), "x_n_pass_cb": len(hits_cb),
        "x_top_rank_rag": (min(hits_rag) if hits_rag else 5),
    }


# ----------------------------------------------------------------- головы ----
def _lr(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


class Head:
    """Логрегрессия + калибровка Платта по OOF-предсказаниям на трейне."""

    def __init__(self, cols, C=1.0, seed=0):
        self.cols, self.C, self.seed = cols, C, seed

    def fit(self, X, y):
        y = np.asarray(y, int)
        self.med = np.nanmedian(X, 0)
        X = self._imp(X)
        oof = np.zeros(len(y))
        k = max(2, min(5, int(min(np.bincount(y, minlength=2)))))
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=self.seed).split(X, y):
            oof[te] = _lr(self.C).fit(X[tr], y[tr]).decision_function(X[te])
        self.platt = LogisticRegression(max_iter=1000).fit(oof[:, None], y)
        self.model = _lr(self.C).fit(X, y)
        self.raw_oof_p = self.platt.predict_proba(oof[:, None])[:, 1]
        return self

    def _imp(self, X):
        X = X.copy()
        i = np.where(np.isnan(X))
        X[i] = np.take(self.med, i[1])
        return X

    def predict(self, X):
        z = self.model.decision_function(self._imp(X))
        return self.platt.predict_proba(z[:, None])[:, 1]

    def coefs(self):
        lr = self.model[-1]
        return dict(zip(self.cols, lr.coef_[0].round(3).tolist()))


class Decomposition:
    def __init__(self, seed=0, eps_cols=None):
        self.seed = seed
        self.eps_cols = eps_cols or HEAD_EPS

    def fit(self, F: dict, idx):
        route, ok_m = F["route"][idx], ~F["cb_refusal"][idx]
        self.hM = Head(HEAD_M, seed=self.seed).fit(mat(F, HEAD_M)[idx][ok_m], F["cb_correct"][idx][ok_m])
        self.hC = Head(HEAD_C, seed=self.seed).fit(mat(F, HEAD_C)[idx], F["golden_any"][idx])
        g = F["golden_any"][idx] == 1
        self.hE = Head(self.eps_cols, seed=self.seed).fit(mat(F, self.eps_cols)[idx][g], 1 - F["correct"][idx][g])
        n = route == "n"
        self.q = float(F["correct"][idx][n].mean()) if n.sum() >= 5 else float(F["correct"][idx].mean())
        return self

    def nodes(self, F: dict, idx):
        M = np.where(F["cb_refusal"][idx], 0.0, self.hM.predict(mat(F, HEAD_M)[idx]))
        C = self.hC.predict(mat(F, HEAD_C)[idx])
        E = self.hE.predict(mat(F, self.eps_cols)[idx])
        return M, C, E

    def predict(self, F: dict, idx, variant: str = "v1"):
        """-> P(верно), разложение риска (len(idx), 5), узлы.

        v1 — строгая формула. v2 — исправленная по коэффициентам сборки: на «согласии»
        M и (1 − eps) — два свидетельства одного ответа, P = σ(logit M + logit(1 − eps));
        на «ниоткуда» вместо константы q — C(1 − eps). Доли причин — из v1, отмасштабированы на риск v2."""
        M, C, E = self.nodes(F, idx)
        r = F["route"][idx]
        a, b, n = (r == "a").astype(float), (r == "b").astype(float), (r == "n").astype(float)
        p = a * M + b * C * (1 - E) + n * self.q
        terms = np.column_stack([a * (1 - M) * C, b * (1 - C) * M, (a + b) * (1 - M) * (1 - C), b * C * E,
                                 n * (1 - self.q) * np.ones_like(M)])
        assert np.allclose(terms.sum(1), 1 - p, atol=1e-9)
        if variant == "v2":
            pa = 1 / (1 + np.exp(-(_logit(M) + _logit(1 - E))))
            p = a * pa + (b + n) * C * (1 - E)
            tot = terms.sum(1, keepdims=True)
            terms = np.where(tot > 0, terms / np.where(tot > 0, tot, 1), 0) * (1 - p)[:, None]
        return p, terms, (M, C, E)


def mat(F: dict, cols) -> np.ndarray:
    return np.column_stack([np.asarray(F[c], float) for c in cols])


def true_cause(F: dict, i: int) -> int:
    """Настоящая причина ошибки по gold (только для анализа). -1 — ответ верный."""
    if F["correct"][i]:
        return -1
    r, g, m = F["route"][i], F["golden_any"][i], F["cb_correct"][i]
    if r == "a":
        return 0 if g else 2
    if r == "b":
        if g:
            return 3
        return 1 if m else 2
    return 4


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def stack_design(F, N, idx):
    """Узлы M, C, eps (логиты) отдельно на каждом маршруте + флаг CB-отказа: 13 признаков."""
    r, cols = F["route"][idx], []
    for rr in "abn":
        ind = (r == rr).astype(float)
        cols += [ind, ind * _logit(N[:, 0]), ind * _logit(N[:, 1]), ind * _logit(N[:, 2])]
    return np.column_stack(cols + [F["cb_refusal"][idx].astype(float)])


STACK_NAMES = [f"{rr}:{n}" for rr in "abn" for n in ("const", "M", "C", "eps")] + ["cb_refusal"]


def stacked_predict(F, tr, te, seed=0, eps_cols=None):
    """Те же узлы, но сборка — логрегрессия по маршрутам (узлы на трейне — out-of-fold)."""
    y = F["correct"]
    Ntr = np.zeros((len(tr), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        Ntr[b] = np.column_stack(Decomposition(seed, eps_cols).fit(F, tr[a]).nodes(F, tr[b]))
    Nte = np.column_stack(Decomposition(seed, eps_cols).fit(F, tr).nodes(F, te))
    lr = LogisticRegression(max_iter=3000).fit(stack_design(F, Ntr, tr), y[tr])
    return lr.predict_proba(stack_design(F, Nte, te))[:, 1], dict(zip(STACK_NAMES, lr.coef_[0].round(3).tolist()))


# -------------------------------------------------------------- сравнения ----
def flat_predict(F, cols, tr, te, extra_route=True):
    X = mat(F, cols)
    if extra_route:
        X = np.column_stack([X, F["route"] == "a", F["route"] == "b", F["cb_refusal"]]).astype(float)
    med = np.nanmedian(X[tr], 0)
    X = X.copy()
    i = np.where(np.isnan(X))
    X[i] = np.take(med, i[1])
    return _lr().fit(X[tr], F["correct"][tr]).predict_proba(X[te])[:, 1]


def ece(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean()
                     for k in range(bins) if (idx == k).any()))


def subsample(dev_idx, src, n_per, rng):
    if n_per >= 10_000:
        return dev_idx
    return np.concatenate([rng.permutation(dev_idx[src[dev_idx] == s])[:n_per] for s in SOURCES])


# ------------------------------------------------------------------- main ----
def load_all(args):
    from analysis.c13_followup import load_setting, load_tad_feats, tad_fit_predict, tad_oof
    table, risk, qids, lab, aux = load_setting(args.dump, args.keep, args.cache_dir, exclude_refusals=True)
    text = extract(args.dump, args.keep / "questions.jsonl", args.out / "text_cache.json")
    ok = (lab >= 0) & (aux["form"] == "short")
    for c in ["franq_alignscore", "franq_se", "franq_eigv", "franq_lexsim", "franq_paramprob"]:
        ok &= ~np.isnan(table[c])
    split = np.asarray(aux["split"])
    dev, test = np.where(ok & (split == "dev"))[0], np.where(ok & (split == "test"))[0]

    tad_path = args.out / "tad.npy"
    if tad_path.exists():
        tad = np.load(tad_path)
    else:
        feats = load_tad_feats(args.keep, qids)
        tad = np.full(len(lab), np.nan)
        print("TAD: OOF на dev и модель на dev для test ...", flush=True)
        tad[dev] = tad_oof(feats, lab, dev)
        tad[test] = tad_fit_predict(feats, lab, dev, test)
        np.save(tad_path, tad)
    risk = dict(risk)
    risk["tad"] = tad

    F = {k: np.asarray(v, float) for k, v in risk.items()}
    tf = [build_text_features(text[q]) for q in qids]
    for k in tf[0]:
        F[k] = np.array([t[k] for t in tf])
    F["correct"] = np.asarray(lab, int)
    F["source"] = np.asarray(aux["source"])
    F["split"] = split
    # sanity: метка дампа = пересчёт по gold
    agree_lab = np.mean([factuality_shortform_v3(text[q]["rag"], text[q]["gold"]) == text[q]["label_factual"]
                         for q in qids])
    return table, risk, F, qids, text, dev, test, float(agree_lab)


def run(args):
    from analysis.c13_followup import franq_predict
    from screener import synthesis
    args.out.mkdir(parents=True, exist_ok=True)
    table, risk, F, qids, text, dev, test, agree_lab = load_all(args)
    y = F["correct"]
    R = {"n_dev": len(dev), "n_test": len(test), "label_recheck_agreement": agree_lab}
    L = []
    say = lambda s="": (print(s, flush=True), L.append(s))
    say(f"# C15 разложение риска: dev {len(dev)}, test {len(test)} (без отказов); метка = пересчёт по gold: "
        f"{agree_lab:.1%}")

    # --- маршруты
    say("\n## Маршруты")
    R["routes"] = {}
    for part, idx in (("dev", dev), ("test", test)):
        for r in "abn":
            m = idx[F["route"][idx] == r]
            R["routes"][f"{part}_{r}"] = {"n": len(m), "share": len(m) / len(idx), "acc": float(y[m].mean()),
                                         "cb_refusal": int(F["cb_refusal"][m].sum())}
            say(f"{part} {r}: n={len(m)} ({len(m) / len(idx):.1%}), точность {y[m].mean():.3f}, "
                f"из них CB-отказ {int(F['cb_refusal'][m].sum())}")

    # --- карта ошибок (по gold)
    say("\n## Карта ошибок (test, фактические причины)")
    tc = np.array([true_cause(F, i) for i in range(len(y))])
    R["error_map"] = {}
    for s in ["all"] + SOURCES:
        m = test if s == "all" else test[F["source"][test] == s]
        wrong = m[tc[m] >= 0]
        cnt = [int((tc[wrong] == k).sum()) for k in range(5)]
        R["error_map"][s] = {"n": len(m), "n_wrong": len(wrong), "counts": cnt}
        say(f"{s:9s} n={len(m)} ошибок {len(wrong)} ({len(wrong) / len(m):.1%}): " +
            ", ".join(f"{CAUSE_SHORT[k]} {cnt[k]} ({cnt[k] / max(1, len(wrong)):.0%})" for k in range(5)))

    # --- метод
    model = Decomposition().fit(F, dev)
    p, terms, (M, C, E) = model.predict(F, test)
    risk_dec = 1 - p
    say("\n## Головы (test)")
    nr = ~F["cb_refusal"][test]
    g = F["golden_any"][test] == 1
    heads = {
        "M": (M[nr], F["cb_correct"][test][nr]), "C": (C, F["golden_any"][test]),
        "eps": (E[g], 1 - y[test][g]),
    }
    R["heads"] = {}
    for h, (pp, yy) in heads.items():
        auc = metrics.auroc(1 - pp, yy) if h != "eps" else metrics.auroc(pp, 1 - yy)
        R["heads"][h] = {"auroc": auc, "ece": ece(pp, yy.astype(float)), "base_rate": float(yy.mean()),
                         "mean_pred": float(pp.mean())}
        say(f"{h:4s} AUROC {auc:.3f}, ECE {ece(pp, yy.astype(float)):.3f}, средн. прогноз {pp.mean():.3f} "
            f"/ факт {yy.mean():.3f}")
    R["coefs"] = {"M": model.hM.coefs(), "C": model.hC.coefs(), "eps": model.hE.coefs(), "q": model.q}

    # --- сравнения
    say("\n## AUROC P(верно) на test")
    yt = y[test]
    feats_all = HEAD_M + HEAD_C + HEAD_EPS
    big_pool = [k for k in risk if not k.startswith("uplift_") and k != "refusal_flag"
                and not np.isnan(F[k][np.r_[dev, test]]).any() and np.std(F[k][test]) > 0]
    p_st, st_coef = stacked_predict(F, dev, test)
    R["stacked_coefs"] = st_coef
    p_v2, _, _ = model.predict(F, test, "v2")
    cmp_ = {
        "Разложение (наш прототип)": risk_dec,
        "Исправленная формула v2": 1 - p_v2,
        "Разложение: узлы + обучаемая сборка по маршрутам": 1 - p_st,
        "NLL (линейка)": F["len_norm_rag"][test],
        "TAD": F["tad"][test],
        "FRANQ статья (SE|EigV)": franq_predict(table, risk, dev, test, y, "franq_se", "franq_eigv"),
        "FRANQ подобранная пара (LexSim|ParamProb)": franq_predict(table, risk, dev, test, y, "franq_lexsim",
                                                                    "franq_paramprob"),
        "Плоская логрегрессия, те же признаки + маршрут": 1 - flat_predict(F, feats_all, dev, test),
        "Плоская логрегрессия, те же признаки без маршрута": 1 - flat_predict(F, feats_all, dev, test, False),
        f"Большой ансамбль dev→test ({len(big_pool)} сигналов, с TAD)":
            synthesis.model().fit(mat(F, big_pool)[dev], 1 - y[dev]).predict_proba(mat(F, big_pool)[test])[:, 1],
    }
    R["auroc"] = {}
    for name, sc in cmp_.items():
        a = metrics.auroc(sc, yt)
        row = {"auroc": a}
        if name != "Разложение (наш прототип)":
            bs = bootstrap.paired_bootstrap(risk_dec, sc, yt, metrics.auroc, n_boot=args.n_boot)
            row["delta_dec_minus"] = bs
            ci = bs.get("ci95") or bs.get("ci") or (bs.get("ci_low"), bs.get("ci_high"))
            say(f"{name:55s} {a:.3f}   Δ(разложение − это) {bs['point_diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        else:
            say(f"{name:55s} {a:.3f}")
        R["auroc"][name] = row
    say("\n## AUROC внутри маршрутов (test)")
    R["within_route"] = {}
    rt = F["route"][test]
    for rr, nm in (("a", "согласие"), ("b", "из пассажей"), ("n", "ниоткуда")):
        I = rt == rr
        row = {"n": int(I.sum()), "strict": metrics.auroc(risk_dec[I], yt[I]), "v2": metrics.auroc(1 - p_v2[I], yt[I]),
               "stacked": metrics.auroc(1 - p_st[I], yt[I]), "M": metrics.auroc(1 - M[I], yt[I]),
               "C": metrics.auroc(1 - C[I], yt[I]), "eps": metrics.auroc(E[I], yt[I])}
        R["within_route"][rr] = row
        say(f"{nm:12s} n={row['n']:4d}  " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "n"))
    R["ece_p_correct"] = {"decomposition": ece(p, yt.astype(float)), "v2": ece(p_v2, yt.astype(float)),
                          "stacked": ece(p_st, yt.astype(float)),
                          "flat": ece(flat_predict(F, feats_all, dev, test), yt.astype(float))}
    say(f"ECE P(верно): разложение {R['ece_p_correct']['decomposition']:.3f}, v2 {R['ece_p_correct']['v2']:.3f}, "
        f"сборка {R['ece_p_correct']['stacked']:.3f}, "
        f"плоская {R['ece_p_correct']['flat']:.3f}")

    say("\n## По источникам (AUROC test)")
    R["by_source"] = {}
    flat_t = 1 - flat_predict(F, feats_all, dev, test)
    fr_t = cmp_["FRANQ статья (SE|EigV)"]
    for s in SOURCES:
        m = F["source"][test] == s
        row = {"decomposition": metrics.auroc(risk_dec[m], yt[m]), "flat": metrics.auroc(flat_t[m], yt[m]),
               "franq": metrics.auroc(fr_t[m], yt[m]), "nll": metrics.auroc(F["len_norm_rag"][test][m], yt[m])}
        R["by_source"][s] = row
        say(f"{s:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))

    # --- причины
    say("\n## Правильно ли названа причина (ошибочные ответы test)")
    tct = tc[test]
    wrong = tct >= 0
    pred_c = terms.argmax(1)
    conf = np.zeros((5, 5), int)
    for t_, p_ in zip(tct[wrong], pred_c[wrong]):
        conf[t_, p_] += 1
    acc_c = float((pred_c[wrong] == tct[wrong]).mean())
    maj = float(np.bincount(tct[wrong], minlength=5).max() / wrong.sum())
    R["cause"] = {"confusion": conf.tolist(), "accuracy": acc_c, "majority_baseline": maj, "per_cause_auroc": {}}
    say(f"точность доминирующей причины {acc_c:.3f} (всегда самая частая причина: {maj:.3f})")
    say("строки — настоящая причина, столбцы — предсказанная: " + " | ".join(CAUSE_SHORT))
    for k in range(5):
        say(f"  {CAUSE_SHORT[k]:9s} " + " ".join(f"{v:5d}" for v in conf[k]))
    for k in range(5):
        lab_k = (tct == k).astype(int)
        if 0 < lab_k.sum() < len(lab_k):
            a = metrics.auroc(terms[:, k], 1 - lab_k)
            R["cause"]["per_cause_auroc"][CAUSE_SHORT[k]] = a
            say(f"  слагаемое «{CAUSES[k]}» как детектор этой причины среди всех ответов: AUROC {a:.3f} "
                f"(n={lab_k.sum()})")

    # --- кривая обучения (без TAD в обоих методах: TAD пришлось бы переобучать на каждой подвыборке)
    say("\n## Кривая обучения (без TAD в обоих методах; 10 подвыборок dev)")
    eps_nt = [c for c in HEAD_EPS if c != "tad"]
    feats_nt = HEAD_M + HEAD_C + eps_nt
    R["learning_curve"] = {}
    for n_per in args.sizes:
        rows = {"decomposition": [], "stacked": [], "flat": []}
        deltas, sig = [], 0
        for seed in range(1 if n_per >= 10_000 else args.n_seeds):
            tr = subsample(dev, F["source"], n_per, np.random.default_rng(seed))
            pd_, _, _ = Decomposition(seed, eps_nt).fit(F, tr).predict(F, test)
            rows["decomposition"].append(metrics.auroc(1 - pd_, yt))
            s_st = 1 - stacked_predict(F, tr, test, seed, eps_nt)[0]
            s_fl = 1 - flat_predict(F, feats_nt, tr, test)
            rows["stacked"].append(metrics.auroc(s_st, yt))
            rows["flat"].append(metrics.auroc(s_fl, yt))
            bs = bootstrap.paired_bootstrap(s_st, s_fl, yt, metrics.auroc, n_boot=args.n_boot_lc, seed=seed)
            deltas.append([bs["point_diff"], bs["ci_low"], bs["ci_high"]])
            sig += bs["ci_low"] > 0
        lbl = "весь dev" if n_per >= 10_000 else f"{n_per}/источник"
        R["learning_curve"][lbl] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in rows.items()}
        d = np.array(deltas)
        R["learning_curve"][lbl]["stacked_minus_flat"] = {"mean": float(d[:, 0].mean()), "ci_low_mean": float(d[:, 1].mean()),
                                                          "ci_high_mean": float(d[:, 2].mean()),
                                                          "seeds_significant": int(sig), "n_seeds": len(d)}
        say(f"{lbl:14s} разложение {np.mean(rows['decomposition']):.3f}±{np.std(rows['decomposition']):.3f}  "
            f"сборка {np.mean(rows['stacked']):.3f}±{np.std(rows['stacked']):.3f}  "
            f"плоская {np.mean(rows['flat']):.3f}±{np.std(rows['flat']):.3f}  | сборка − плоская "
            f"{d[:, 0].mean():+.3f} [{d[:, 1].mean():+.3f}, {d[:, 2].mean():+.3f}], значимо в {sig}/{len(d)} подвыборках")

    # --- примеры
    say("\n## Примеры для слайдов")
    R["examples"] = []
    pos = {q: j for j, q in enumerate(np.array(qids)[test])}
    for k in [0, 1, 3, 2]:
        cand = np.where((tct == k) & (pred_c == k))[0]
        chosen = [pos[q] for q in args.examples if q in pos and tct[pos[q]] == k]
        if not len(cand) and not chosen:
            continue
        j = chosen[0] if chosen else cand[np.argmax(terms[cand, k])]
        i = test[j]
        rec = text[qids[i]]
        ex = {"cause": CAUSES[k], "qid": qids[i], "question": rec["question"], "gold": rec["gold"][:3],
              "rag": rec["rag"], "cb": rec["cb"], "route": F["route"][i], "M": float(M[j]), "C": float(C[j]),
              "eps": float(E[j]), "p_correct": float(p[j]),
              "terms": dict(zip(CAUSE_SHORT, terms[j].round(3).tolist())),
              "top_passage": rec["passages"][0][:300]}
        R["examples"].append(ex)
        say(f"[{CAUSES[k]}] {qids[i]}: {rec['question']}\n  gold {rec['gold'][:3]} | RAG «{rec['rag']}» | "
            f"CB «{rec['cb']}» | маршрут {F['route'][i]}\n  M {M[j]:.2f} C {C[j]:.2f} eps {E[j]:.2f} → "
            f"P(верно) {p[j]:.2f}; риск: " + ", ".join(f"{a} {b:.2f}" for a, b in zip(CAUSE_SHORT, terms[j])))

    # --- сохранить предсказания для графиков
    np.savez(args.out / "test_preds.npz", qids=np.array(qids)[test], p=p, terms=terms, M=M, C=C, E=E,
             route=F["route"][test], true_cause=tct, correct=yt, source=F["source"][test])
    (args.out / "c15_decomposition.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float))
    (args.out / "c15_decomposition.txt").write_text("\n".join(L) + "\n")
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--keep", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-lc", type=int, default=500, help="бутстрап на каждую подвыборку кривой обучения")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--examples", nargs="*", default=["popqa_12558", "triviaqa_2781", "nq_1898", "popqa_6462"],
                    help="qid примеров для слайдов (с чистым gold); иначе — самый уверенный по каждой причине")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 400, 10_000])
    run(ap.parse_args())


if __name__ == "__main__":
    main()
