"""How much does the *encoder* matter? (relates to the learned-encoder question)

The weighting function only sees distances. Its protection against
paraphrased clones depends on one ratio the encoder controls:

    tightness = d(task, its paraphrase) / d(task, nearest *different* task)

We vary encoder quality without changing the model by changing how many
sample prompts describe each task (more prompts -> less sampling noise ->
paraphrases land closer). For each setting: 20 paraphrased clones of each of
19 subjects (every third), alpha = 1. Reports tightness, how much the cloned
subject's weight inflates, and leaderboard Kendall tau.

Run:  python encoder_quality.py   (about 5 minutes on 4 CPUs)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from clone_weights import clone_weights_multiscale
from mmlu_data import load
from task_embedding import TaskEncoder, task_text

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
K, ALPHA, DIM = 20, 1.0, 8


def robust(args):
    Zs, seed = args
    return clone_weights_multiscale(Zs, alpha=ALPHA, n_radii=24, k=3000, seed=seed)


if __name__ == "__main__":
    import argparse
    default_procs = max(1, (os.cpu_count() or 2) // 2)
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=default_procs,
                    help=f"worker processes (default: half the cores = {default_procs})")
    procs = max(1, ap.parse_args().procs)
    print(f"using {procs} worker processes")

    scores, n_eval, Q = load()
    subjects = list(scores.index)
    X = scores.values
    corpus = [q for s in subjects for q in Q[s]]
    picked = list(range(0, len(subjects), 3))

    rows = []
    for n_q in [5, 15, 40, 100]:
        enc = TaskEncoder(corpus)
        base = [task_text(s, Q[s], n_q, np.random.default_rng(i)) for i, s in enumerate(subjects)]
        enc.fit(base, dim=DIM)
        Z = enc.transform(base)
        D = np.linalg.norm(Z[:, None] - Z[None], axis=2)
        np.fill_diagonal(D, np.inf)
        nn = D.min(1)
        jobs, aug, tight = [(Z, 0)], [], []
        for i in picked:
            s, rng = subjects[i], np.random.default_rng(777 + i)
            Zc = enc.transform([task_text(s, Q[s], n_q, rng, variant=1 + j) for j in range(K)])
            Xc = rng.binomial(n_eval[s], X[i], size=(K, X.shape[1])) / n_eval[s]
            tight.append(np.median(np.linalg.norm(Zc - Z[i], axis=1)) / nn[i])
            aug.append((np.vstack([Z, Zc]), np.vstack([X, Xc])))
            jobs.append((aug[-1][0], i))
        with Pool(procs) as p:
            W = p.map(robust, jobs, chunksize=1)
        w0, Wa = W[0], W[1:]
        L0 = w0 @ X
        infl = [w[np.r_[i, np.arange(len(subjects), len(w))]].sum() / w0[i] for i, w in zip(picked, Wa)]
        taus = [kendalltau(w @ Xa, L0).statistic for w, (_, Xa) in zip(Wa, aug)]
        rows.append(dict(prompts_per_task=n_q, median_tightness=np.median(tight),
                         mean_class_inflation=np.mean(infl), mean_tau=np.mean(taus)))
        print(rows[-1], flush=True)

    rows.append(dict(prompts_per_task="uniform weights", median_tightness=np.nan,
                     mean_class_inflation=(K + 1) * len(subjects) / (len(subjects) + K),
                     mean_tau=np.nan))
    df = pd.DataFrame(rows).round(3)
    df.to_csv(os.path.join(OUT, "encoder_quality.csv"), index=False)
    print(df.to_string(index=False))
