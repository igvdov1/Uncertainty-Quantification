"""
C13 follow-up: FRANQ против наших методов — четыре проверки на уже посчитанных
данных (CPU, без GPU):

  1. Кривая обучения: TAD, FRANQ (статья и подобранная пара), ансамбли D и E
     при 50/100/200/400/600 обучающих вопросах на источник (dev), по 10
     случайных подвыборок; оценка всегда на полном test.
  2. Разбивка по источникам (NQ, TriviaQA, PopQA, WebQ) на test, с bootstrap
     разности к FRANQ.
  3. Качество против стоимости: методы и ансамбли по бюджету генераций.
  4. Гибрид: формула FRANQ с context-sufficiency вместо AlignScore и нашими
     сигналами (в т.ч. TAD) в ветках faithful/unfaithful; пара подбирается по
     CV на dev.

TAD для dev-записей (нужен как признак ансамблей и гибрида) — out-of-fold по
5 фолдам dev; на test — модель, обученная на всём dev (как в mech_fit).

Запуск (из architect_folder/; нужен кэш таблицы сигналов скринера):
    python -m analysis.c13_followup --dump ../c4_dump/dump_final.jsonl --keep ../c4_keep \
        --cache-dir ../screener_cache --out ../runner_folder/c13_followup
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from dump_assembly.mech_fit import fit_tad, tad_score
from screener import bootstrap, metrics, registry, run_screener, synthesis
from screener import franq as F

SIDECARS = ["semantic_clusters.jsonl", "gpu_cards.jsonl", "gpu_cards2.jsonl", "ccp.jsonl", "local_cards.jsonl",
            "mech_cards.jsonl", "franq_features.jsonl"]
SIZES = [50, 100, 200, 400, 600]          # вопросов на источник; 600 = весь dev
N_SEEDS = 10
SOURCES = ["nq", "popqa", "triviaqa", "webq"]

# Стоимость сверх одного жадного RAG-ответа (что нужно в проде, а не в нашем стенде)
COST = {
    "len_norm_rag": "0", "max_nll_rag": "0", "answer_len_rag": "0", "qpp_nqc": "0 (скоры ретривера)",
    "topk_spread": "0 (скоры ретривера)",
    "ats_max_nll": "0 (+линейная голова)", "ats_nll": "0 (+линейная голова)",
    "intrygue_mean_k5": "0 (внимание при генерации)", "attn_ctx_mean": "0 (внимание при генерации)",
    "tad": "0 (внимание + обучение на dev)",
    "p_true_rag": "+1 проход", "ctx_sufficiency": "+1 проход", "verbalized_conf_rag": "+1 короткая генерация",
    "semantic_entropy_rag": "+10 сэмплов + NLI", "selfcheck_nli_rag": "+10 сэмплов + NLI",
    "ncp_q_cross": "+10 closed-book сэмплов + NLI",
    "sre_entropy_all": "+3 перефраза: 3 ретрива, 12 генераций + NLI",
    "FRANQ статья": "+10 сэмплов + NLI + AlignScore",
    "FRANQ подбор пары": "+10 сэмплов + AlignScore + 1 проход без контекста",
}
BUDGETS = {
    "без сэмплов (0 доп. генераций)": ["len_norm_rag", "max_nll_rag", "answer_len_rag", "ats_max_nll", "ats_nll",
                                       "intrygue_mean_k5", "attn_ctx_mean", "qpp_nqc", "topk_spread", "tad"],
    "+1–2 прохода (self-eval)": ["p_true_rag", "ctx_sufficiency", "verbalized_conf_rag"],
    "+10 сэмплов (как FRANQ)": ["semantic_entropy_rag", "selfcheck_nli_rag", "ncp_rag", "mean_sample_len_rag",
                                "lexical_entropy_rag", "franq_eigv", "franq_lexsim", "franq_degmat"],
}


def load_setting(dump: Path, keep: Path, cache_dir: Path, exclude_refusals: bool):
    sc = [keep / s for s in SIDECARS]
    key = run_screener.cache_key(dump, sc, False, exclude_refusals)
    path = cache_dir / f"table_{key}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path}: сначала прогнать скринер с этими sidecar (run_franq_compare.sh)")
    table, qids, labels, _, sources, aux = pickle.load(open(path, "rb"))
    risk = run_screener.to_risk_scores(table, registry.signal_polarity())
    return table, risk, np.array(qids), labels["factual"], aux


def load_tad_feats(keep: Path, qids) -> list:
    out = []
    for q in qids:
        z = np.load(keep / "mech_out" / f"{q}.npz")
        out.append((z["tad_att"], z["tad_logp"]))
    return out


def tad_fit_predict(feats, lab, train_idx, pred_idx):
    m1, m2 = fit_tad([feats[i] for i in train_idx], lab[train_idx].astype(float))
    return np.array([tad_score(feats[i], m1, m2) for i in pred_idx])


def tad_oof(feats, lab, idx, seed=0) -> np.ndarray:
    out = np.zeros(len(idx))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, lab[idx]):
        out[te] = tad_fit_predict(feats, lab, idx[tr], idx[te])
    return out


def logreg_predict(cols, risk, train_idx, test_idx, lab):
    x_tr = np.column_stack([risk[c][train_idx] for c in cols])
    x_te = np.column_stack([risk[c][test_idx] for c in cols])
    return synthesis.model().fit(x_tr, 1 - lab[train_idx]).predict_proba(x_te)[:, 1]


def franq_predict(table, risk, train_idx, test_idx, lab, f, u, pfaith="franq_alignscore"):
    err = (1 - lab).astype(float)
    p = table[pfaith]
    m = F.Franq(f, u).fit(p[train_idx], risk[f][train_idx], risk[u][train_idx], err[train_idx])
    return m.risk(p[test_idx], risk[f][test_idx], risk[u][test_idx])


def tune_pair(table, risk, train_idx, lab, pool, pfaith="franq_alignscore", seed=0):
    err = (1 - lab[train_idx]).astype(float)
    p = table[pfaith][train_idx]
    best = None
    for f in pool:
        for u in pool:
            out = np.zeros(len(train_idx))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(err, err):
                m = F.Franq(f, u).fit(p[tr], risk[f][train_idx][tr], risk[u][train_idx][tr], err[tr])
                out[te] = m.risk(p[te], risk[f][train_idx][te], risk[u][train_idx][te])
            a = metrics.auroc(out, 1 - err)
            if best is None or a > best[0]:
                best = (a, f, u)
    return best[1], best[2]


def subsample(dev_idx, src, n_per, rng):
    if n_per >= 600:
        return dev_idx
    return np.concatenate([rng.permutation(dev_idx[src[dev_idx] == s])[:n_per] for s in SOURCES])


def run_setting(name, table, risk, qids, lab, aux, feats, out: dict):
    ok = (lab >= 0) & (aux["form"] == "short")
    for c in ["franq_alignscore", "franq_se", "franq_eigv", "franq_lexsim", "franq_paramprob", "franq_degmat"]:
        ok &= ~np.isnan(table[c])
    src = aux["source"]
    dev = np.where(ok & (aux["split"] == "dev"))[0]
    test = np.where(ok & (aux["split"] == "test"))[0]
    lt = lab[test]
    res = {"n_dev": len(dev), "n_test": len(test)}
    print(f"\n######## {name}: dev {len(dev)}, test {len(test)}", flush=True)

    # TAD: OOF на dev и модель на всём dev для test -> признак "tad" для ансамблей и гибрида
    tad = np.full(len(lab), np.nan)
    tad[dev] = tad_oof(feats, lab, dev)
    tad[test] = tad_fit_predict(feats, lab, dev, test)
    risk = dict(risk)
    risk["tad"] = tad
    print(f"  TAD test AUROC {metrics.auroc(tad[test], lt):.3f} (OOF dev {metrics.auroc(tad[dev], lab[dev]):.3f})",
          flush=True)

    franq_pool = ["franq_se", "franq_eigv", "franq_degmat", "franq_lexsim", "franq_msp", "franq_maxnli_ccp",
                  "franq_paramprob", "len_norm_rag"]
    d_cols = synthesis.SETS["D: C+конфликт знаний"]
    e_cols = sorted(n for n, v in risk.items() if not n.startswith("franq_") and n not in synthesis.EXCLUDE_FROM_POOL
                    and not np.isnan(v[np.concatenate([dev, test])]).any() and np.std(v[dev]) > 0)

    # ---- 1. кривая обучения
    curve = {}
    for n_per in SIZES:
        seeds = [0] if n_per >= 600 else range(N_SEEDS)
        rows = {k: [] for k in ("TAD", "FRANQ статья", "FRANQ подбор пары", "ансамбль D", "ансамбль E")}
        for seed in seeds:
            tr = subsample(dev, src, n_per, np.random.default_rng(seed))
            rows["TAD"].append(metrics.auroc(tad_fit_predict(feats, lab, tr, test), lt))
            rows["FRANQ статья"].append(metrics.auroc(
                franq_predict(table, risk, tr, test, lab, "franq_se", "franq_eigv"), lt))
            f, u = tune_pair(table, risk, tr, lab, franq_pool, seed=seed)
            rows["FRANQ подбор пары"].append(metrics.auroc(franq_predict(table, risk, tr, test, lab, f, u), lt))
            # для ансамблей TAD на train — OOF внутри подвыборки, на test — обученный на подвыборке
            r2 = dict(risk)
            t2 = np.full(len(lab), np.nan)
            t2[tr] = tad_oof(feats, lab, tr, seed)
            t2[test] = tad_fit_predict(feats, lab, tr, test)
            r2["tad"] = t2
            rows["ансамбль D"].append(metrics.auroc(logreg_predict(d_cols, r2, tr, test, lab), lt))
            rows["ансамбль E"].append(metrics.auroc(logreg_predict(e_cols, r2, tr, test, lab), lt))
        curve[n_per * 4] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}
        print(f"  train {n_per * 4:5d}: " + "  ".join(f"{k} {m:.3f}±{s:.3f}" for k, (m, s) in curve[n_per * 4].items()),
              flush=True)
    res["curve"] = curve

    # ---- финальные предсказания на test (train = весь dev)
    preds = {"NLL": risk["len_norm_rag"][test], "p_true": risk["p_true_rag"][test], "TAD": tad[test],
             "FRANQ статья": franq_predict(table, risk, dev, test, lab, "franq_se", "franq_eigv")}
    f, u = tune_pair(table, risk, dev, lab, franq_pool)
    preds["FRANQ подбор пары"] = franq_predict(table, risk, dev, test, lab, f, u)
    res["franq_tuned_pair"] = (f, u)
    preds["ансамбль D"] = logreg_predict(d_cols, risk, dev, test, lab)
    preds["ансамбль E"] = logreg_predict(e_cols, risk, dev, test, lab)

    # ---- 4. гибрид
    hyb_pool = franq_pool + ["tad", "ats_max_nll", "p_true_rag", "sre_entropy_all", "ncp_q_cross"]
    hybrids = {}
    for pf in ("franq_alignscore", "ctx_sufficiency"):
        hybrids[f"{pf}: SE|EigV"] = franq_predict(table, risk, dev, test, lab, "franq_se", "franq_eigv", pf)
        f2, u2 = tune_pair(table, risk, dev, lab, hyb_pool, pf)
        hybrids[f"{pf}: подбор с нашими сигналами ({f2}|{u2})"] = franq_predict(table, risk, dev, test, lab, f2, u2, pf)
    hybrids["логрегрессия на тех же входах (ctx_sufficiency, TAD, ParametricProb, LexSim)"] = logreg_predict(
        ["ctx_sufficiency", "tad", "franq_paramprob", "franq_lexsim"], risk, dev, test, lab)
    res["hybrid"] = {}
    for k, r in hybrids.items():
        bs = bootstrap.paired_bootstrap(r, preds["FRANQ статья"], lt, metrics.auroc, n_boot=1000)
        res["hybrid"][k] = {"auroc": metrics.auroc(r, lt), "vs_franq_paper": (bs["point_diff"], bs["ci_low"], bs["ci_high"])}
    preds["гибрид: ctx_sufficiency + подбор"] = hybrids[[k for k in hybrids if k.startswith("ctx_sufficiency: подбор")][0]]

    # ---- 3. стоимость
    cost = {}
    for s, c in COST.items():
        if s in risk and not np.isnan(risk[s][test]).any():
            cost[s] = {"cost": c, "auroc": metrics.auroc(risk[s][test], lt)}
    cost["FRANQ статья"] = {"cost": COST["FRANQ статья"], "auroc": metrics.auroc(preds["FRANQ статья"], lt)}
    cost["FRANQ подбор пары"] = {"cost": COST["FRANQ подбор пары"],
                                 "auroc": metrics.auroc(preds["FRANQ подбор пары"], lt)}
    cum, budget_rows = [], {}
    for b, cols in BUDGETS.items():
        cum += [c for c in cols if c in risk and not np.isnan(risk[c][np.concatenate([dev, test])]).any()]
        p = logreg_predict(cum, risk, dev, test, lab)
        bs = bootstrap.paired_bootstrap(p, preds["FRANQ подбор пары"], lt, metrics.auroc, n_boot=1000)
        budget_rows[f"ансамбль: {b}"] = {"k": len(cum), "auroc": metrics.auroc(p, lt),
                                         "vs_franq_tuned": (bs["point_diff"], bs["ci_low"], bs["ci_high"])}
        if b.startswith("без сэмплов"):
            preds["ансамбль без сэмплов"] = p
    res["cost"], res["budget"] = cost, budget_rows

    # ---- 2. по источникам
    per = {}
    for s in SOURCES:
        m = src[test] == s
        per[s] = {"n": int(m.sum()), "доля ошибок": float(1 - lt[m].mean()),
                  **{k: metrics.auroc(v[m], lt[m]) for k, v in preds.items()}}
        for a, b in (("TAD", "FRANQ статья"), ("ансамбль E", "FRANQ подбор пары"),
                     ("ансамбль без сэмплов", "FRANQ подбор пары")):
            bs = bootstrap.paired_bootstrap(preds[a][m], preds[b][m], lt[m], metrics.auroc, n_boot=1000)
            per[s][f"Δ {a} − {b}"] = (bs["point_diff"], bs["ci_low"], bs["ci_high"])
    res["per_source"] = per
    res["overall"] = {k: metrics.auroc(v, lt) for k, v in preds.items()}
    out[name] = res


def print_report(out: dict) -> None:
    for name, r in out.items():
        print(f"\n================ {name} (dev {r['n_dev']}, test {r['n_test']}) ================")
        print("\n1. Кривая обучения (AUROC на test, среднее ± sd по подвыборкам; train = вопросов dev)")
        for n, row in r["curve"].items():
            print(f"  {n:5d}: " + "  ".join(f"{k} {m:.3f}±{s:.3f}" for k, (m, s) in row.items()))
        print("\n2. По источникам (AUROC на test)")
        keys = list(r["overall"])
        print("  " + " " * 10 + "".join(f"{k[:16]:>18s}" for k in keys))
        for s, row in r["per_source"].items():
            print(f"  {s:9s}" + "".join(f"{row[k]:18.3f}" for k in keys) + f"   (n={row['n']}, ошибок {row['доля ошибок']:.2f})")
            for k, v in row.items():
                if k.startswith("Δ"):
                    print(f"      {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        print("  все     " + "".join(f"{r['overall'][k]:18.3f}" for k in keys))
        print("\n3. Стоимость и качество")
        for s, v in sorted(r["cost"].items(), key=lambda kv: -kv[1]["auroc"]):
            print(f"  {s:24s} AUROC {v['auroc']:.3f}   {v['cost']}")
        for b, v in r["budget"].items():
            d = v["vs_franq_tuned"]
            print(f"  {b:52s} k={v['k']:2d}  AUROC {v['auroc']:.3f}  Δ к FRANQ (подбор) {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
        print(f"\n4. Гибрид (FRANQ-формула; подобранная пара FRANQ: {r['franq_tuned_pair']})")
        for k, v in r["hybrid"].items():
            d = v["vs_franq_paper"]
            print(f"  {k:80s} AUROC {v['auroc']:.3f}  Δ к FRANQ статьи {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--keep", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = {}
    for name, excl in (("без отказов", True), ("все ответы", False)):
        table, risk, qids, lab, aux = load_setting(args.dump, args.keep, args.cache_dir, excl)
        feats = load_tad_feats(args.keep, qids)
        run_setting(name, table, risk, qids, lab, aux, feats, out)
    args.out.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print_report(out)


if __name__ == "__main__":
    main()
