"""
Компоненты FRANQ (Fadeeva et al., arXiv 2505.21072; код stat-ml/rag_uncertainty,
ветка sequence_level) на нашем дампе — отдельным прогоном, без пересборки дампа.
Сама формула FRANQ, калибровка и сравнение с нашими сигналами — screener/franq.py.

FRANQ для короткого ответа (статья, §2.2, ур. 4):
    P(true) = P(faithful)·P(true | faithful) + (1 − P(faithful))·P(true | unfaithful)
P(faithful) — AlignScore на (вопрос ∘ ответ, ретрив); P(true | ·) — UQ-методы по
сэмплам, откалиброванные изотонической регрессией.

Здесь считаются сырые компоненты (как в LM-Polygraph / rag_uncertainty, без
наших модификаций), по одной строке на запись:
  franq_alignscore  — AlignScore-large (yzha/AlignScore, режим nli_sp; код
                      rag_uncertainty/sequence_level/calculators/alignscore_utils.py),
                      claim = вопрос + ' ' + ответ, контекст = блок пассажей промпта.
                      Это P(faithful), «больше — надёжнее».
  franq_se          — Semantic Entropy (LM-Polygraph, class_probability_estimation='sum'):
                      классы по двусторонней entailment (argmax) deberta-large-mnli по
                      10 RAG-сэмплам без вопроса, вероятность класса — logsumexp
                      правдоподобий сэмплов.
  franq_eigv        — Sum of Eigenvalues (EigValLaplacian_NLI_score_entail):
                      W = (E + Eᵀ)/2 по P(entail), нормированный лапласиан, Σ max(0, 1 − λ).
  franq_degmat      — Degree Matrix (DegMat_NLI_score_entail): tr(K − D)/K².
  franq_lexsim      — Lexical Similarity rougeL: −среднее ROUGE-L F по парам сэмплов.
  franq_maxnli_ccp  — MaxNLI ccp: −max по пассажам entail/(entail + contra),
                      premise = пассаж, hypothesis = вопрос + ' ' + ответ.
  franq_paramprob   — ParametricProb: −Σ log p(токены RAG-ответа | вопрос без пассажей)
                      (наш closed-book промпт v2, teacher forcing Llama).
  franq_msp         — Maximum Sequence Probability: −Σ log p жадного RAG-ответа (из дампа).
Все, кроме franq_alignscore, — неопределённость (больше — хуже), как в LM-Polygraph.

Запуск (из architect_folder/):
    python -m dump_assembly.franq extract --dump dump_full.jsonl --out franq_input.jsonl
    python -m dump_assembly.franq run --input franq_input.jsonl --out franq_features.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from .resume import completed_qids

DEFAULT_GENERATOR = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_NLI = "microsoft/deberta-large-mnli"            # как lm_polygraph.utils.deberta.Deberta
ALIGNSCORE_CKPT = "https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-large.ckpt"
DEFAULT_FRANQ_REPO = Path("rag_uncertainty/sequence_level")
LONGFORM = "franq_longform"


def iter_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---- формулы LM-Polygraph (без моделей) -------------------------------------

def unique_matrix(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Как SemanticMatrixCalculator: NLI считается по уникальным сэмплам."""
    uniq, inv = np.unique(np.array(texts, dtype=object), return_inverse=True)
    return list(uniq), inv


def expand(mat: np.ndarray, inv: np.ndarray) -> np.ndarray:
    return mat[inv, :][:, inv]


def semantic_classes(is_entail: np.ndarray) -> list[int]:
    """SemanticClassesCalculator: сэмпл i попадает в первый класс, с представителем
    которого entailment в обе стороны (argmax NLI = ENTAILMENT)."""
    n = is_entail.shape[0]
    reps, cls = [], []
    for i in range(n):
        for c, r in enumerate(reps):
            if is_entail[r, i] and is_entail[i, r]:
                cls.append(c)
                break
        else:
            reps.append(i)
            cls.append(len(reps) - 1)
    return cls


def semantic_entropy(classes: list[int], sample_ll: list[float]) -> float:
    """SemanticEntropy('sum'): −mean_j log P(класс сэмпла j), P(класса) = logsumexp
    правдоподобий его сэмплов (без нормировки — как в LM-Polygraph)."""
    ll = np.asarray(sample_ll, dtype=float)
    class_lp = {c: np.logaddexp.reduce(ll[[j for j, k in enumerate(classes) if k == c]]) for c in set(classes)}
    return float(-np.mean([class_lp[c] for c in classes]))


def eig_val_laplacian(entail: np.ndarray) -> float:
    from scipy.linalg import eigh
    w = (entail + entail.T) / 2
    d_inv_sqrt = np.linalg.inv(np.sqrt(np.diag(w.sum(axis=1))))
    lap = np.eye(len(w)) - d_inv_sqrt @ w @ d_inv_sqrt
    return float(sum(max(0.0, 1 - lam) for lam in eigh(lap, eigvals_only=True)))


def deg_mat(entail: np.ndarray) -> float:
    w = (entail + entail.T) / 2
    k = len(w)
    return float(np.trace(k - np.diag(w.sum(axis=1))) / k ** 2)


def lexical_similarity(texts: list[str], scorer) -> float:
    sims = [scorer.score(texts[i], texts[j])["rougeL"].fmeasure
            for i in range(len(texts)) for j in range(i + 1, len(texts))]
    return float(-np.mean(sims)) if sims else float("nan")


def max_nli_ccp(probs: list[dict]) -> float:
    return float(-max(p["entail"] / (p["entail"] + p["contra"]) for p in probs))


def retrieval_block(passages: list[str]) -> str:
    """Контекст для AlignScore — блок пассажей в том виде, в каком он стоит в промпте
    (generation.build_prompt_ids: «Passage i: …»)."""
    return "".join(f"Passage {i + 1}: {p}\n" for i, p in enumerate(passages)).strip()


# ---- модели -------------------------------------------------------------------

class NLI:
    """deberta-large-mnli как lm_polygraph.utils.deberta.Deberta: softmax по 3 классам."""

    def __init__(self, model_name: str, device: str, batch_size: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        lab = {l.upper(): i for i, l in self.model.config.id2label.items()}
        self.ent, self.con, self.neu = lab["ENTAILMENT"], lab["CONTRADICTION"], lab["NEUTRAL"]

    def probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        out = []
        for s in range(0, len(pairs), self.batch_size):
            chunk = pairs[s:s + self.batch_size]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out.append(self.model(**enc).logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))


def load_alignscorer(repo_dir: Path, device: str, cache_dir: str | None):
    """AlignScorer из кода авторов FRANQ (модуль грузится по пути — без импорта
    их пакета calculators/ и LM-Polygraph)."""
    path = Path(repo_dir) / "calculators" / "alignscore_utils.py"
    if not path.exists():
        raise FileNotFoundError(f"{path}: нужен клон github.com/stat-ml/rag_uncertainty (см. scripts/run_franq.sh)")
    spec = importlib.util.spec_from_file_location("franq_alignscore_utils", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.AlignScorer(model="roberta-large", batch_size=16, device=device, ckpt_path=ALIGNSCORE_CKPT,
                           evaluation_mode="nli_sp", cache_dir=cache_dir)


class Generator:
    def __init__(self, model_name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto").eval()
        self.special = set(self.tok.all_special_ids)

    def parametric_nll(self, question: str, greedy: list[int], prompt_version: str) -> float:
        """−Σ log p(токены ответа | closed-book промпт); спецтокены (конец ответа) не входят —
        как aligned_token_ids утверждения в ParametricProb."""
        from .generation import build_prompt_ids
        prompt_ids, _ = build_prompt_ids(self.tok, question, None, prompt_version)
        ids = self.torch.tensor([prompt_ids + greedy], device=self.model.device)
        with self.torch.no_grad():
            logp = self.model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float().log_softmax(-1)
        tok = self.torch.tensor(greedy, device=logp.device)
        lp = logp[self.torch.arange(len(greedy)), tok].cpu().numpy()
        keep = [i for i, t in enumerate(greedy) if t not in self.special]
        return float(-lp[keep].sum()) if keep else float("nan")


# ---- команды --------------------------------------------------------------

def cmd_extract(args) -> None:
    n = 0
    with open(args.out, "w") as fout:
        for r in iter_jsonl(args.dump):
            if r.get("source") == LONGFORM:
                continue
            rag = r["rag"]
            fout.write(json.dumps({
                "qid": r["qid"], "question": r["question"], "prompt_version": r.get("prompt_version", "v2"),
                "passages": [p["text"] for p in r.get("passages", [])],
                "answer": rag["answer"], "greedy_tokens": rag["greedy_tokens"],
                "msp": float(-np.sum(rag["token_logprobs"])),
                "samples": rag.get("samples", []),
                "sample_ll": [float(np.sum(lp)) for lp in rag.get("sample_logprobs", [])],
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"Готово: {n} записей -> {args.out}")


def record_features(r: dict, nli: NLI, aligner, gen: Generator, rouge) -> dict[str, float]:
    claim = f"{r['question']} {r['answer']}"
    out = {"franq_msp": r["msp"]}
    # P(faithful): AlignScore(вопрос ∘ ответ, ретрив)
    out["franq_alignscore"] = float(aligner.score(contexts=[retrieval_block(r["passages"])], claims=[claim])[0]) \
        if r["passages"] else float("nan")
    # MaxNLI ccp по пассажам
    if r["passages"]:
        p = nli.probs([(psg, claim) for psg in r["passages"]])
        out["franq_maxnli_ccp"] = max_nli_ccp([{"entail": x[nli.ent], "contra": x[nli.con]} for x in p])
    else:
        out["franq_maxnli_ccp"] = float("nan")
    # сэмпловые: матрица NLI по уникальным сэмплам (без вопроса — как в LM-Polygraph)
    samples = r["samples"]
    if len(samples) >= 2:
        uniq, inv = unique_matrix(samples)
        probs = nli.probs(list(itertools.product(uniq, uniq))).reshape(len(uniq), len(uniq), 3)
        entail = expand(probs[..., nli.ent], inv)
        is_entail = expand(probs.argmax(-1) == nli.ent, inv)
        out["franq_se"] = semantic_entropy(semantic_classes(is_entail), r["sample_ll"]) \
            if len(r["sample_ll"]) == len(samples) else float("nan")
        out["franq_eigv"] = eig_val_laplacian(entail)
        out["franq_degmat"] = deg_mat(entail)
        out["franq_lexsim"] = lexical_similarity(samples, rouge)
    else:
        out.update({k: float("nan") for k in ("franq_se", "franq_eigv", "franq_degmat", "franq_lexsim")})
    out["franq_paramprob"] = (gen.parametric_nll(r["question"], r["greedy_tokens"], r["prompt_version"])
                              if gen is not None else float("nan"))
    return out


def cmd_run(args) -> None:
    import torch
    from rouge_score import rouge_scorer
    done = completed_qids(args.out)
    todo = [r for r in iter_jsonl(args.input) if r["qid"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} уже посчитано, к обработке {len(todo)}")
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nli = NLI(args.nli_model, device)
    aligner = load_alignscorer(args.franq_repo, device, args.cache_dir)
    # без Llama (карта < 24 ГБ): ParametricProb = NaN, остальные компоненты считаются
    gen = None if args.no_paramprob else Generator(args.generator)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    with open(args.out, "a") as fout:
        for n, r in enumerate(todo):
            try:
                sig = record_features(r, nli, aligner, gen, rouge)
            except Exception as e:  # одна запись не роняет прогон
                print(f"  {r['qid']} FAILED: {e}", file=sys.stderr)
                continue
            fout.write(json.dumps({"qid": r["qid"], "models": {"nli": args.nli_model, "alignscore": ALIGNSCORE_CKPT,
                                                               "generator": args.generator}, "signals": sig}) + "\n")
            if (n + 1) % 100 == 0:
                fout.flush()
                print(f"  {n + 1}/{len(todo)}")
    print(f"Готово -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--dump", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.set_defaults(fn=cmd_extract)
    p = sub.add_parser("run")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--generator", default=DEFAULT_GENERATOR)
    p.add_argument("--nli-model", default=DEFAULT_NLI)
    p.add_argument("--franq-repo", type=Path, default=DEFAULT_FRANQ_REPO,
                   help="rag_uncertainty/sequence_level — оттуда берётся код AlignScore авторов FRANQ")
    p.add_argument("--cache-dir", default=None, help="куда скачать чекпойнт AlignScore (по умолчанию кэш torch.hub)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--no-paramprob", action="store_true",
                   help="не загружать Llama: без ParametricProb (влезает в 16 ГБ; нет композиции claim-конфига)")
    p.set_defaults(fn=cmd_run)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
