"""Figures for mmlu_experiment.py, drawn from its saved CSVs in results/.

Run on its own to (re)draw the figures without rerunning the experiment:
    python plot_mmlu.py
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")


def make_figures(out: str = OUT, k_adv: int = 20) -> None:
    E1 = pd.read_csv(os.path.join(out, "mmlu_clone_sweep.csv"))
    E2 = pd.read_csv(os.path.join(out, "mmlu_adversarial.csv"))
    W0 = pd.read_csv(os.path.join(out, "mmlu_weights.csv"), index_col=0)
    m_sub, m_mod = len(W0), len(E2)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    g = E1.groupby(["kind", "k"]).mean(numeric_only=True)
    ax = axes[0]
    for kind, ls in [("exact", "--"), ("paraphrase", "-")]:
        gk = g.loc[kind]
        ax.plot(gk.index, gk.tau_uniform, ls, c="#c0504d", label=f"uniform, {kind}")
        ax.plot(gk.index, gk.tau_robust, ls, c="#2f6db3", label=f"clone-robust, {kind}")
    ax.set_xlabel("clones added to one subject")
    ax.set_ylabel("Kendall tau vs original leaderboard")
    ax.set_title(f"Leaderboard stability (mean over {m_sub} subjects)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for kind, ls in [("exact", "--"), ("paraphrase", "-")]:
        gk = g.loc[kind]
        ax.plot(gk.index, gk.share_uniform, ls, c="#c0504d", label=f"uniform, {kind}")
        ax.plot(gk.index, gk.share_robust, ls, c="#2f6db3", label=f"clone-robust, {kind}")
    ax.set_xlabel("clones added to one subject")
    ax.set_ylabel("total weight of subject + its clones")
    ax.set_title("Weight captured by the cloned subject")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    lim = m_mod + 1
    ax.scatter(E2.rank_uniform, E2.best_rank_uniform, s=14, c="#c0504d", label="uniform")
    ax.scatter(E2.rank_robust, E2.best_rank_robust, s=14, c="#2f6db3", label="clone-robust")
    ax.plot([1, lim], [1, lim], c="gray", lw=0.8)
    ax.set_xlabel("rank on original suite")
    ax.set_ylabel(f"best rank after {k_adv} clones of one subject")
    ax.set_title("Adversary picks the subject to clone")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mmlu_clones.png"), dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 10))
    order = W0.clone_robust_text.sort_values().index
    ax.barh(range(m_sub), W0.loc[order, "clone_robust_text"], color="#2f6db3")
    ax.axvline(1 / m_sub, c="#c0504d", ls="--", label=f"uniform 1/{m_sub}")
    ax.set_yticks(range(m_sub))
    ax.set_yticklabels([s.replace("_", " ") for s in order], fontsize=7)
    ax.set_xlabel("clone-robust weight (text embedding, f_nu)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mmlu_weights.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    make_figures()
    print(f"figures written to {OUT}")
