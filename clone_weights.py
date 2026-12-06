"""
Clone-robust weighting functions in Euclidean space.

Implements the "local voting" construction of Berriaud & Wattenhofer,
"Clone-Robust Weights in Metric Spaces" (arXiv:2502.03576v3), Section 4-5.

Setup
-----
S = {x_1, ..., x_m} is a finite set of points in R^n (e.g. benchmark tasks,
already embedded with a Euclidean distance). Put an open ball of radius r
around every point. Every location z inside the union of balls is a "voter"
who splits one unit of voting power equally among the points whose ball
contains z. The weight of x is the share of total volume it collects:

    g_r(S)(x) = (1 / vol(U)) * integral over B_r(x) of  1 / depth(z)  dz,
    depth(z)  = #{ y in S : |z - y| < r },  U = union of all balls.

Theorem 1: g_r satisfies positivity, symmetry, clone fairness, continuity
and 2r-locality. Theorem 2: any mixture f_nu(S) = int nu(r) g_r(S) dr over
radii r in [0, alpha] does too (with locality 2*alpha).

Exact evaluation is #P-hard-ish (volume of a union of balls), so we use the
paper's Monte Carlo estimators (Algorithm 1 for g_r, Algorithm 3 for f_nu).
`exact_weights_1d` gives an exact answer in one dimension for testing.
"""
from __future__ import annotations

import numpy as np


def _uniform_unit_ball(k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """k points drawn uniformly from the unit ball in R^n."""
    g = rng.standard_normal((k, n))
    g /= np.linalg.norm(g, axis=1, keepdims=True)  # uniform direction
    radius = rng.random(k) ** (1.0 / n)            # radial CDF is t^n
    return g * radius[:, None]


def clone_weights(S, r: float, k: int = 20_000, seed: int | None = 0) -> np.ndarray:
    """Monte Carlo estimate of g_r(S) (Algorithm 1 in the paper).

    S : (m, n) array, one row per element (task).
    r : ball radius. Elements further than 2r apart do not interact at all;
        elements much closer than r behave as clones and share weight.
    k : samples per element. Error per weight ~ 1/sqrt(k).
    Returns an (m,) array of nonnegative weights summing to 1.
    """
    S = np.atleast_2d(np.asarray(S, dtype=float))
    m, n = S.shape
    rng = np.random.default_rng(seed)
    N = np.empty(m)
    for i in range(m):
        # Only points within 2r of x_i can have balls overlapping B_r(x_i).
        nbrs = S[np.linalg.norm(S - S[i], axis=1) < 2 * r]
        z = S[i] + r * _uniform_unit_ball(k, n, rng)          # voters in B_r(x_i)
        d = np.linalg.norm(z[:, None, :] - nbrs[None, :, :], axis=2)
        depth = (d < r).sum(axis=1)                           # >= 1 (x_i itself)
        N[i] = np.mean(1.0 / depth)  # = (1/vol B_r) * integral of 1/depth over B_r(x_i)
    # sum_i N_i * vol(B_r) = vol(union), so normalizing by the sum is exact.
    return N / N.sum()


def clone_weights_multiscale(S, alpha: float, n_radii: int = 32, k: int = 5_000,
                             radii_dist: str = "uniform", seed: int | None = 0) -> np.ndarray:
    """Monte Carlo estimate of f_nu(S) = E_{r ~ nu}[g_r(S)] (Algorithm 3).

    nu is uniform on [0, alpha] by default. Averaging over radii avoids
    committing to one "clone scale" and smooths the weights.
    """
    rng = np.random.default_rng(seed)
    if radii_dist != "uniform":
        raise ValueError("only radii_dist='uniform' is implemented")
    radii = rng.uniform(0, alpha, size=n_radii)
    radii = radii[radii > 1e-12]
    W = [clone_weights(S, r, k=k, seed=int(rng.integers(2**31))) for r in radii]
    return np.mean(W, axis=0)


def exact_weights_1d(points, r: float) -> np.ndarray:
    """Exact g_r(S) for points on the real line (balls are intervals).

    Used to sanity-check the Monte Carlo estimator.
    """
    x = np.asarray(points, dtype=float).ravel()
    cuts = np.unique(np.concatenate([x - r, x + r]))
    w = np.zeros(len(x))
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        inside = np.abs(mid - x) < r          # depth is constant on (a, b)
        if inside.any():
            w[inside] += (b - a) / inside.sum()
            total += b - a
    return w / total
