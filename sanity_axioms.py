"""Step 1: synthetic sanity checks of the paper's axioms in R^2.

Checks g_r (Theorem 1) and the multi-scale f_nu (Theorem 2) on small point
sets where the right answer is known. Each check prints PASS/FAIL with the
measured quantity, and a figure is saved to results/sanity_axioms.png.

Run:  python sanity_axioms.py
"""
from __future__ import annotations

import os

import numpy as np

from clone_weights import clone_weights, clone_weights_multiscale, exact_weights_1d

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
np.set_printoptions(precision=3, suppress=True)
K = 40_000          # Monte Carlo samples per point; std error ~ 0.5/sqrt(K) ~ 0.003
TOL = 0.015         # tolerance for "equal" weights under MC noise
r = 1.0
results = []


def check(name, ok, detail):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def g(S, **kw):
    return clone_weights(np.asarray(S, float), r, k=K, **kw)


# Axiom 1: positivity ---------------------------------------------------------
rng = np.random.default_rng(0)
S = np.vstack([rng.normal(0, 0.02, (20, 2)), [[0.5, 0.0]], [[4, 4]]])
w = g(S)
check("A1 positivity", (w > 0).all(), f"min weight {w.min():.4f} over {len(S)} points "
      "(20 tight clones + 2 others)")

# Axiom 2: symmetry -----------------------------------------------------------
tri = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])          # equilateral, overlapping balls
w = g(tri)
check("A2 symmetry (equilateral triangle)", np.ptp(w) < TOL, f"weights {w}")
sq = np.array([[0, 0], [1.2, 0], [1.2, 1.2], [0, 1.2]])
w = g(sq)
check("A2 symmetry (square)", np.ptp(w) < TOL, f"weights {w}")
# non-trivial isometry: mirror pairs on a line at 0, 0.7, 2.0, 2.7 (reflection about 1.35)
line = np.array([[0, 0], [0.7, 0], [2.0, 0], [2.7, 0]])
w = g(line)
check("A2 symmetry (mirror pairs on a line)", abs(w[0] - w[3]) < TOL and abs(w[1] - w[2]) < TOL,
      f"weights {w}")

# Axiom 3: clone fairness ----------------------------------------------------
# Two points at distance delta inside a larger irregular set: weights must
# converge as delta -> 0, regardless of where other points are.
base = np.array([[0, 0], [1.3, 0.2], [0.4, 1.1], [3.0, 3.0]])
gaps = []
for delta in [0.5, 0.2, 0.05, 0.01]:
    S = np.vstack([base, base[0] + [delta, 0]])
    w = g(S)
    gaps.append((delta, abs(w[0] - w[-1])))
mono = all(b[1] <= a[1] + TOL / 2 for a, b in zip(gaps, gaps[1:]))
check("A3 clone fairness", gaps[-1][1] < TOL and mono,
      "|w(x)-w(x')| by distance: " + ", ".join(f"{d}:{v:.3f}" for d, v in gaps))

# Axiom 4: individual continuity ---------------------------------------------
# Perturb every point by at most delta; max weight change must shrink with delta.
S0 = rng.uniform(0, 3, (8, 2))
w0 = g(S0, seed=1)
changes = []
for delta in [0.3, 0.1, 0.03, 0.01]:
    pert = rng.normal(size=S0.shape)
    pert *= delta / np.linalg.norm(pert, axis=1, keepdims=True)
    changes.append((delta, np.abs(g(S0 + pert, seed=1) - w0).max()))
check("A4 continuity", changes[-1][1] < TOL and changes[0][1] > changes[-1][1],
      "max |dw| by perturbation size: " + ", ".join(f"{d}:{v:.3f}" for d, v in changes))

# Axiom 6: 2r-locality under addition of a clone ------------------------------
# Far group (> 2r from the clone) keeps its weights *relative to each other and
# in absolute terms up to the change in total union volume*. The paper states
# locality for the unnormalized vote mass; after normalization, far weights
# move only through the shared normalizer, and adding a perfect clone does not
# change the union at all -> far weights must be unchanged.
near = np.array([[0, 0], [0.8, 0.3]])
far = np.array([[6, 0], [6.9, 0.4], [6.2, 1.0]])
S = np.vstack([near, far])
w_before = g(S, seed=3)
w_after = g(np.vstack([S, near[0] + [1e-4, 0]]), seed=3)
dfar = np.abs(w_after[2:5] - w_before[2:5]).max()
check("A6 locality (perfect clone leaves far points alone)", dfar < TOL,
      f"far weights before {w_before[2:]}, after {w_after[2:5]}")

# Clone-proofness -----------------------------------------------------------
# (a) Isolated task (no other task within 2r): k copies of it must keep the
#     class's total weight exactly where one copy was.
iso = np.vstack([far, [[0, 0]]])               # task at the origin is > 2r from the rest
tot_iso = []
for kcl in [0, 1, 3, 10, 30]:
    clones = rng.normal(0, 1e-3, (kcl, 2))
    w = g(np.vstack([iso, clones]), seed=4)
    tot_iso.append((kcl, w[3:].sum()))
spread = max(t for _, t in tot_iso) - min(t for _, t in tot_iso)
check("Clone-proofness, isolated task", spread < TOL,
      "class weight: " + ", ".join(f"k={k}:{t:.3f}" for k, t in tot_iso)
      + f"   (uniform: {1/4:.3f} -> {31/34:.3f})")

# (b) Task with a near (non-clone) neighbour. The paper deliberately does NOT
#     ask for a constant class total here (it rejects Axiom 5 as too strong):
#     clones may win the shared overlap region from the neighbour. What g_r
#     guarantees is that (i) far tasks are untouched (Axiom 6) and (ii) the
#     class can never exceed vol(B_r(x)) / vol(union), however many clones.
def ball_share(S, x, n=400_000, seed=0):
    rng_ = np.random.default_rng(seed)
    lo, hi = S.min(0) - r, S.max(0) + r
    z = rng_.uniform(lo, hi, (n, 2))
    in_union = (np.linalg.norm(z[:, None] - S[None], axis=2) < r).any(1)
    return (np.linalg.norm(z - x, axis=1) < r)[in_union].mean()
cap = ball_share(S, near[0])
totals = []
for kcl in [0, 1, 3, 10, 30]:
    clones = near[0] + rng.normal(0, 1e-3, (kcl, 2))
    w = g(np.vstack([S, clones]), seed=4)
    totals.append((kcl, w[0] + w[5:].sum(), w[2:5].sum()))
far_spread = max(t[2] for t in totals) - min(t[2] for t in totals)
check("Clone-proofness, task with a near neighbour", far_spread < TOL and totals[-1][1] <= cap + TOL,
      "class weight: " + ", ".join(f"k={k}:{c:.3f}" for k, c, _ in totals)
      + f"  | cap vol(B)/vol(U) = {cap:.3f} | far group {totals[0][2]:.3f} -> {totals[-1][2]:.3f}"
      + f"  (uniform class: {1/5:.3f} -> {31/35:.3f})")

# Monte Carlo vs exact (1-D) ----------------------------------------------------
pts = np.array([0.0, 0.1, 0.15, 1.2, 3.0])
e = exact_weights_1d(pts, r)
m = clone_weights(pts[:, None], r, k=200_000)
check("MC estimator matches exact 1-D weights", np.abs(e - m).max() < 0.005,
      f"max abs error {np.abs(e - m).max():.4f}")

# Multi-scale f_nu inherits the axioms ----------------------------------------
w = clone_weights_multiscale(tri, alpha=2.0, k=10_000)
check("f_nu symmetry (triangle)", np.ptp(w) < TOL, f"weights {w}")
tot = []
for kcl in [0, 10]:
    clones = rng.normal(0, 1e-3, (kcl, 2))
    w = clone_weights_multiscale(np.vstack([iso, clones]), alpha=2.0, k=10_000, seed=5)
    tot.append(w[3:].sum())
check("f_nu clone-proofness, isolated task", abs(tot[0] - tot[1]) < 2 * TOL,
      f"clone-class weight with 0 vs 10 clones: {tot[0]:.3f} vs {tot[1]:.3f}")

# Figure: continuity path -----------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    base = np.array([[0.0, 0.0], [5.0, 0.0]])
    ds = np.linspace(0, 3, 31)
    W = np.array([g(np.vstack([base, [[d + 1e-9, 0]]]), seed=7) for d in ds])
    ax = axes[0]
    for j, (lab, ls) in enumerate([("task at origin", "-"), ("far task", "-"),
                                   ("moving extra task", "--")]):
        ax.plot(ds, W[:, j], ls, label=lab, lw=2 if j == 0 else 1.5)
    ax.axvline(2 * r, ls=":", c="gray")
    ax.text(2 * r + 0.03, 0.45, "2r", color="gray")
    ax.set_xlabel("distance of extra task from origin task")
    ax.set_ylabel("weight g_r")
    ax.set_title("Continuity: clone slides away (r = 1)")
    ax.legend(frameon=False)

    ks = np.arange(0, 31, 2)
    cw, uw = [], []
    for kcl in ks:
        clones = near[0] + rng.normal(0, 1e-3, (kcl, 2))
        w = g(np.vstack([S, clones]), seed=8)
        cw.append(w[0] + w[5:].sum())
        uw.append((1 + kcl) / (len(S) + kcl))
    ax = axes[1]
    ax.plot(ks, uw, c="#c0504d", label="uniform")
    ax.plot(ks, cw, c="#2f6db3", label="clone-robust g_r")
    ax.set_xlabel("number of clones added to one task")
    ax.set_ylabel("total weight of the cloned task + clones")
    ax.axhline(cap, ls=":", c="gray")
    ax.text(ks[-1], cap + 0.02, "cap vol(B)/vol(U)", color="gray", ha="right")
    ax.set_title("Cloning a task that has one near neighbour")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "sanity_axioms.png"), dpi=130)
    print(f"\nfigure: {os.path.join(OUT, 'sanity_axioms.png')}")
except ImportError:
    pass

print(f"\n{sum(ok for _, ok in results)}/{len(results)} checks passed")
