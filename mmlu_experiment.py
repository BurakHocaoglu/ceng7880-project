"""Steps 2-3: clone-robust weights on a real benchmark (HELM MMLU).

Tasks   = the 57 MMLU subjects.  Models = 79 HELM models.  Score = accuracy.
Metric space = forward text embedding of each subject (description + sample
prompts, see task_embedding.py), Euclidean on L2-normalised vectors
(= monotone in cosine distance), fixed 8-d PCA.
Weights = multi-scale f_nu with nu = Uniform[0, alpha] (Theorem 2, Algorithm 3).

Experiments
  E0  Weights on the original 57 subjects; leaderboard under uniform vs
      clone-robust weights.
  E1  Clone sweep: add k clones of one subject (k = 0..40), averaged over all
      57 choices of subject. Two clone types:
        exact      identical text and identical scores (distance 0)
        paraphrase different description wording + different sample of the
                   subject's questions; scores re-sampled binomially with the
                   subject's test size (as if it were a fresh test split).
      Stability = Kendall tau between the leaderboard on the augmented suite
      and the leaderboard on the original suite, same weighting method.
  E2  Adversarial cloning: for each model, an adversary picks the one subject
      whose 20 paraphrased clones lift that model highest. Compare best
      achievable rank under uniform vs clone-robust weights.
  E3  Radius sensitivity of E1/E2 headline numbers.

Run:  python mmlu_experiment.py           (about 25 minutes on 4 CPUs)
"""
from __future__ import annotations

import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from backward_embedding import embed_tasks_from_scores
from clone_weights import clone_weights_multiscale
from mmlu_data import load
from plot_mmlu import make_figures   # imports matplotlib: fail at startup, not after the run
from task_embedding import TaskEncoder, task_text

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

DIM = 8          # PCA dimension of the text embedding
ALPHA = 1.0      # nu = Uniform[0, ALPHA]; pairwise median distance ~1.3, NN median ~0.38
N_RADII, K_MC = 24, 3000
K_SWEEP = [0, 1, 2, 5, 10, 20, 40]
K_ADV = 20
N_Q = 40         # sample prompts per task text


def robust(Zs, alpha=ALPHA, seed=0):
    return clone_weights_multiscale(Zs, alpha=alpha, n_radii=N_RADII, k=K_MC, seed=seed)


def _robust_job(args):
    Zs, alpha, seed = args
    return robust(Zs, alpha, seed)


PROCS = max(1, (os.cpu_count() or 2) // 2)   # overridden by --procs


def robust_many(jobs, procs=None):
    """Run many (Z, alpha, seed) weight computations in parallel."""
    with Pool(procs or PROCS) as p:
        return p.map(_robust_job, jobs, chunksize=1)


def leaderboard(w, Xs):
    return w @ Xs                                   # (n_models,)


def tau(a, b):
    return kendalltau(a, b).statistic


def rank_of(totals, j):
    return int((totals > totals[j]).sum()) + 1


def make_clones(i, k, kind, rng):
    """Return (Z_clones (k, DIM), X_clones (k, n_models))."""
    if k == 0:
        return np.zeros((0, DIM)), np.zeros((0, m_mod))
    if kind == "exact":
        return np.repeat(Z[i:i + 1], k, 0), np.repeat(X[i:i + 1], k, 0)
    s = subjects[i]
    texts = [task_text(s, Q[s], N_Q, rng, variant=1 + j) for j in range(k)]
    Xc = rng.binomial(n_eval[s], np.clip(X[i], 0, 1), size=(k, m_mod)) / n_eval[s]
    return enc.transform(texts), Xc


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=PROCS,
                    help=f"worker processes (default: half the cores = {PROCS})")
    PROCS = max(1, ap.parse_args().procs)
    print(f"using {PROCS} worker processes")

    t0 = time.time()
    scores, n_eval, Q = load()
    subjects, models = list(scores.index), list(scores.columns)
    X = scores.values                                   # (57, 79)
    m_sub, m_mod = X.shape

    corpus = [q for s in subjects for q in Q[s]]
    enc = TaskEncoder(corpus)
    base_text = [task_text(s, Q[s], N_Q, np.random.default_rng(i)) for i, s in enumerate(subjects)]
    enc.fit(base_text, dim=DIM)
    Z = enc.transform(base_text)
    print(f"text embedding: {DIM}-d PCA keeps {enc.explained:.0%} of variance")

    # ---------------------------------------------------------------------------
    # E0: weights on the original suite
    # ---------------------------------------------------------------------------
    w_uni = np.full(m_sub, 1 / m_sub)
    w_txt = robust(Z)
    Zb, _ = embed_tasks_from_scores(X, k=3)
    w_bwd = clone_weights_multiscale(Zb, alpha=0.6, n_radii=N_RADII, k=K_MC)
    W0 = pd.DataFrame({"uniform": w_uni, "clone_robust_text": w_txt,
                       "clone_robust_scores": w_bwd}, index=subjects)
    W0.to_csv(os.path.join(OUT, "mmlu_weights.csv"))

    L0 = pd.DataFrame({k: leaderboard(W0[k].values, X) for k in W0}, index=models)
    L0.to_csv(os.path.join(OUT, "mmlu_leaderboards.csv"))
    e0 = {
        "tau_uniform_vs_text": tau(L0.uniform, L0.clone_robust_text),
        "tau_uniform_vs_scores": tau(L0.uniform, L0.clone_robust_scores),
        "top_text": W0.clone_robust_text.sort_values(ascending=False).head(8).round(4).to_dict(),
        "bottom_text": W0.clone_robust_text.sort_values().head(8).round(4).to_dict(),
        "top10_uniform": list(L0.uniform.sort_values(ascending=False).index[:10]),
        "top10_text": list(L0.clone_robust_text.sort_values(ascending=False).index[:10]),
    }
    print("\nE0 base weights (text):  max/min ratio "
          f"{w_txt.max() / w_txt.min():.1f}, tau(uniform, robust) = {e0['tau_uniform_vs_text']:.3f}")
    print("   most weight :", e0["top_text"])
    print("   least weight:", e0["bottom_text"])

    # ---------------------------------------------------------------------------
    # E1: clone sweep, averaged over the cloned subject
    # ---------------------------------------------------------------------------
    rows = []
    for kind in ["exact", "paraphrase"]:
        for k in K_SWEEP:
            aug = []
            for i in range(m_sub):
                Zc, Xc = make_clones(i, k, kind, np.random.default_rng(10_000 * k + i))
                aug.append((np.vstack([Z, Zc]), np.vstack([X, Xc])))
            W = robust_many([(Za, ALPHA, i) for i, (Za, _) in enumerate(aug)]) if k else [w_txt] * m_sub
            for i, ((Za, Xa), wr) in enumerate(zip(aug, W)):
                wu = np.full(len(Za), 1 / len(Za))
                cls = np.r_[i, np.arange(m_sub, len(Za))]
                rows.append(dict(kind=kind, k=k, subject=subjects[i],
                                 tau_uniform=tau(leaderboard(wu, Xa), L0.uniform),
                                 tau_robust=tau(leaderboard(wr, Xa), L0.clone_robust_text),
                                 share_uniform=wu[cls].sum(), share_robust=wr[cls].sum(),
                                 share_robust_base=w_txt[i]))
            print(f"E1 {kind:10s} k={k:2d} done ({time.time() - t0:.0f}s)", flush=True)
    E1 = pd.DataFrame(rows)
    E1.to_csv(os.path.join(OUT, "mmlu_clone_sweep.csv"), index=False)
    e1 = E1.groupby(["kind", "k"])[["tau_uniform", "tau_robust", "share_uniform",
                                    "share_robust"]].agg(["mean", "min"]).round(3)
    print(e1)

    # ---------------------------------------------------------------------------
    # E2: adversarial cloning (20 paraphrased clones of the best subject per model)
    # ---------------------------------------------------------------------------
    aug20 = []
    for i in range(m_sub):
        Zc, Xc = make_clones(i, K_ADV, "paraphrase", np.random.default_rng(777 + i))
        aug20.append((np.vstack([Z, Zc]), np.vstack([X, Xc])))
    W20 = robust_many([(Za, ALPHA, i) for i, (Za, _) in enumerate(aug20)])
    aug = [(leaderboard(np.full(len(Za), 1 / len(Za)), Xa), leaderboard(w, Xa))
           for (Za, Xa), w in zip(aug20, W20)]
    print(f"E2 weights done ({time.time() - t0:.0f}s)")
    adv = []
    for j, m in enumerate(models):
        r0u, r0r = rank_of(L0.uniform.values, j), rank_of(L0.clone_robust_text.values, j)
        best_u = min(rank_of(a[0], j) for a in aug)
        best_r = min(rank_of(a[1], j) for a in aug)
        adv.append(dict(model=m, rank_uniform=r0u, best_rank_uniform=best_u,
                        rank_robust=r0r, best_rank_robust=best_r))
    E2 = pd.DataFrame(adv)
    E2.to_csv(os.path.join(OUT, "mmlu_adversarial.csv"), index=False)
    e2 = {
        "median_rank_gain_uniform": float((E2.rank_uniform - E2.best_rank_uniform).median()),
        "median_rank_gain_robust": float((E2.rank_robust - E2.best_rank_robust).median()),
        "mean_rank_gain_uniform": float((E2.rank_uniform - E2.best_rank_uniform).mean()),
        "mean_rank_gain_robust": float((E2.rank_robust - E2.best_rank_robust).mean()),
        "n_models_can_reach_top1_uniform": int((E2.best_rank_uniform == 1).sum()),
        "n_models_can_reach_top1_robust": int((E2.best_rank_robust == 1).sum()),
        "n_models_can_reach_top5_uniform": int((E2.best_rank_uniform <= 5).sum()),
        "n_models_can_reach_top5_robust": int((E2.best_rank_robust <= 5).sum()),
        "n_models_already_top5": int((E2.rank_uniform <= 5).sum()),
    }
    print("E2", json.dumps(e2, indent=1))

    # ---------------------------------------------------------------------------
    # E3: radius sensitivity (paraphrase, k = 20, all subjects)
    # ---------------------------------------------------------------------------
    e3 = []
    for alpha in [0.25, 0.5, 1.0, 2.0]:
        wb = robust(Z, alpha=alpha)
        Lb = leaderboard(wb, X)
        Wa = robust_many([(Za, alpha, i) for i, (Za, _) in enumerate(aug20)])
        taus = [tau(leaderboard(wr, Xa), Lb) for (Za, Xa), wr in zip(aug20, Wa)]
        shares = [wr[np.r_[i, np.arange(m_sub, len(wr))]].sum() / wb[i] for i, wr in enumerate(Wa)]
        e3.append(dict(alpha=alpha, tau_base_vs_uniform=tau(Lb, L0.uniform),
                       weight_max_over_min=wb.max() / wb.min(),
                       mean_tau_after_20_clones=np.mean(taus), min_tau=np.min(taus),
                       mean_class_inflation=np.mean(shares), max_class_inflation=np.max(shares)))
        print(f"E3 alpha={alpha} done ({time.time() - t0:.0f}s)")
    E3 = pd.DataFrame(e3).round(3)
    E3.to_csv(os.path.join(OUT, "mmlu_radius_sensitivity.csv"), index=False)
    print(E3.to_string(index=False))
    json.dump({"E0": e0, "E2": e2}, open(os.path.join(OUT, "mmlu_summary.json"), "w"), indent=1)

    # ---------------------------------------------------------------------------
    # Figures (plot_mmlu.py redraws them from the CSVs above)
    # ---------------------------------------------------------------------------
    make_figures(OUT, k_adv=K_ADV)
    print(f"\ndone in {time.time() - t0:.0f}s; results in {OUT}")
