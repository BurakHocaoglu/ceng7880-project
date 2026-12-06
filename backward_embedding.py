"""
Backward task embeddings: place tasks in R^k using how a population of models
scores on them, then feed the points to clone_weights.

Input: a score matrix X of shape (n_tasks, n_models).

Pipeline (embed_tasks_from_scores):
  1. Optional model weights w (one per model, summing to 1). Use them to stop a
     large family of near-identical models from dominating the geometry. They
     can come from clone_weights applied to the models themselves
     (model_clone_weights below): the same redundancy problem, one level up.
  2. Row standardization (weighted mean / std per task). After scaling by
     1/sqrt(2), the Euclidean distance between two tasks is sqrt(1 - rho),
     where rho is their (weighted) Pearson correlation across models:
        rho = 1   -> distance 0     (perfect clones)
        rho = 0   -> distance 1
        rho = -1  -> distance sqrt(2)
  3. Floors and ceilings. A task that every model aces (or fails) has a tiny
     std; dividing by it would blow measurement noise up into a random,
     "unique-looking" direction that steals weight. We divide by
     max(std, min_std) instead, so such tasks shrink toward the origin
     (they carry little signal) and are flagged in the returned mask.
  4. Low-rank reduction: keep the top-k singular directions (task loadings
     times singular values), which removes noise and keeps the dimension small
     so that the radius r keeps its meaning (clone scale ~ r / sqrt(dim)).
"""
from __future__ import annotations

import numpy as np

from clone_weights import clone_weights


def embed_tasks_from_scores(X, k: int | None = 3, model_weights=None,
                            min_std: float = 0.02):
    """Return (Z, low_signal) where Z is (n_tasks, k) and low_signal flags
    tasks whose weighted std across models is below min_std."""
    X = np.asarray(X, dtype=float)
    n, m = X.shape
    w = np.full(m, 1.0 / m) if model_weights is None else np.asarray(model_weights, float)
    w = w / w.sum()

    mu = X @ w
    C = X - mu[:, None]
    std = np.sqrt((C ** 2) @ w)
    low_signal = std < min_std
    Z = C / np.maximum(std, min_std)[:, None]           # weighted z-scores
    Z = Z * np.sqrt(w)[None, :] / np.sqrt(2.0)          # => ||z_a - z_b|| = sqrt(1 - rho)

    if k is not None and k < min(n, m):
        U, s, _ = np.linalg.svd(Z, full_matrices=False)  # Z = U diag(s) V^T
        Z = U[:, :k] * s[:k]                              # distances shrink only by dropped noise
    return Z, low_signal


def model_clone_weights(X, r: float = 0.3, k: int | None = 3, **kw):
    """Clone-robust weights for the *models*, from their score profiles
    across tasks (the transpose problem)."""
    Zm, _ = embed_tasks_from_scores(np.asarray(X).T, k=k)
    return clone_weights(Zm, r, **kw)


def backward_task_weights(X, r: float = 0.3, k: int | None = 3,
                          reweight_models: bool = False, model_r: float = 0.3,
                          low_signal: str = "keep", **kw):
    """Convenience: score matrix -> clone-robust task weights.

    low_signal="keep" weights floor/ceiling tasks like any other (they sit
    together near the origin and share weight). low_signal="drop" gives them
    weight 0 and weights the rest. Dropping breaks positivity (Axiom 1) for
    those tasks, but they barely separate models anyway: a task every model
    scores 0.99 on adds nearly the same constant to every model's total.
    """
    w_models = model_clone_weights(X, r=model_r, k=k) if reweight_models else None
    Z, low = embed_tasks_from_scores(X, k=k, model_weights=w_models)
    if low_signal == "drop" and low.any() and not low.all():
        w = np.zeros(len(Z))
        w[~low] = clone_weights(Z[~low], r, **kw)
        return w, low, w_models
    return clone_weights(Z, r, **kw), low, w_models
