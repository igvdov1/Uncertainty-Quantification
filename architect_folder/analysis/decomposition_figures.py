"""
Графики C15 для слайдов (PNG, светлый фон): карта ошибок, матрица причин,
кривая обучения, разложение риска на примерах.

    python -m analysis.decomposition_figures --out ../runner_folder/c15_decomposition
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # категориальные слоты 1–5
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e4e3df", "#ffffff"
CAUSES = ["память перебила\nпассажи", "пассажи перебили\nпамять", "ответа нет\nнигде", "ошибка\nизвлечения",
          "ответ\nниоткуда"]
CAUSES_1L = [c.replace("\n", " ") for c in CAUSES]
SRC_NAMES = {"all": "все", "nq": "NQ", "popqa": "PopQA", "triviaqa": "TriviaQA", "webq": "WebQ"}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})


def fig_error_map(R, out):
    rows = ["all", "nq", "triviaqa", "popqa", "webq"]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for yi, s in enumerate(rows):
        e = R["error_map"][s]
        cnt = np.array(e["counts"], float)
        share = cnt / cnt.sum()
        left = 0.0
        for k, v in enumerate(share):
            if v <= 0:
                continue
            ax.barh(yi, v - 0.004, left=left, height=0.62, color=SERIES[k], edgecolor=SURF, linewidth=0)
            if v >= 0.05:
                ax.text(left + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=10, color=TEXT)
            left += v
        ax.text(1.01, yi, f"{e['n_wrong']} ошибок из {e['n']}", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(range(len(rows)), [SRC_NAMES[s] for s in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
    ax.legend(handles, CAUSES_1L, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
              fontsize=9, handlelength=1, columnspacing=1.2)
    ax.set_title("Откуда берутся ошибки (test, без отказов; причина – по gold)", loc="left", fontsize=12,
                 pad=34)
    fig.tight_layout()
    fig.savefig(out / "fig_error_map.png", dpi=200)
    plt.close(fig)


def fig_confusion(R, out):
    conf = np.array(R["cause"]["confusion"], float)
    keep = conf.sum(1) > 0
    conf = conf[keep][:, keep]
    labels = [c for c, k in zip(CAUSES, keep) if k]
    norm = conf / conf.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f3f7fd", "#257de0", "#0d3f7a"])
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({int(conf[i, j])})", ha="center", va="center", fontsize=9,
                    color=SURF if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(labels)), labels, fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
    ax.set_xlabel("причина, названная методом")
    ax.set_ylabel("настоящая причина (по gold)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    acc, maj = R["cause"]["accuracy"], R["cause"]["majority_baseline"]
    ax.set_title(f"Верно ли названа причина: {acc:.0%} ошибок\n(всегда самая частая причина: {maj:.0%})",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_cause_confusion.png", dpi=200)
    plt.close(fig)


def fig_learning(R, out):
    lc = R["learning_curve"]
    keys = list(lc)
    n_dev = R["n_dev"]
    xs = [int(k.split("/")[0]) * 4 if "/" in k else n_dev for k in keys]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, col, lab in (("decomposition", SERIES[0], "строгая формула"), ("stacked", SERIES[2], "узлы + сборка"),
                           ("flat", SERIES[1], "плоская логрегрессия")):
        m = [lc[k][name][0] for k in keys]
        s = [lc[k][name][1] for k in keys]
        ax.errorbar(xs, m, yerr=s, color=col, lw=2, marker="o", ms=6, capsize=0, elinewidth=1,
                    markeredgecolor=SURF, markeredgewidth=1.5)
        ax.text(xs[-1] * 1.06, m[-1], lab, color=TEXT, va="center", fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(x) for x in xs[:-2]] + ["", f"весь dev\n{xs[-1]}"])
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 2.4)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlabel("обучающих вопросов (dev)")
    ax.set_ylabel("AUROC на test")
    ax.set_title("Кривая обучения (без TAD в обоих методах)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curve.png", dpi=200)
    plt.close(fig)


def fig_examples(R, out):
    ex = R["examples"]
    if not ex:
        return
    fig, axes = plt.subplots(len(ex), 1, figsize=(10, 1.55 * len(ex) + 0.6))
    axes = np.atleast_1d(axes)
    order = ["mem>ctx", "ctx>mem", "nowhere", "extract", "no-source"]
    for ax, e in zip(axes, ex):
        left = 0.0
        for k, key in enumerate(order):
            v = e["terms"][key]
            if v <= 0.005:
                continue
            ax.barh(0, v - 0.003, left=left, height=0.5, color=SERIES[k])
            if v >= 0.08:
                ax.text(left + v / 2, 0, f"{v:.2f}", ha="center", va="center", fontsize=9)
            left += v
        ax.barh(0, 1 - left, left=left, height=0.5, color="#ececea")
        ax.text(left + (1 - left) / 2, 0, f"P(верно) {e['p_correct']:.2f}", ha="center", va="center",
                fontsize=9, color=TEXT2)
        q = e["question"] if len(e["question"]) < 80 else e["question"][:77] + "…"
        ax.set_title(f"«{q}»  RAG: {e['rag'][:40]} · без пассажей: {e['cb'][:40]} · gold: {e['gold'][0][:30]}",
                     loc="left", fontsize=9, color=TEXT)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES] + [plt.Rectangle((0, 0), 1, 1, color="#ececea")]
    fig.legend(handles, CAUSES_1L + ["верно"], ncol=3, loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig_examples.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    R = json.loads((out / "c15_decomposition.json").read_text())
    fig_error_map(R, out)
    fig_confusion(R, out)
    fig_learning(R, out)
    fig_examples(R, out)
    print("ok:", sorted(p.name for p in out.glob("fig_*.png")))


if __name__ == "__main__":
    main()
