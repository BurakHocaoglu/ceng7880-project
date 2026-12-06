"""Backward-embedding demos on synthetic score matrices. Run: python demo_backward.py"""
import numpy as np

from backward_embedding import backward_task_weights, embed_tasks_from_scores

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(0)
sigmoid = lambda t: 1 / (1 + np.exp(-t))

# Ground truth: three latent skills A, B, C.
# Tasks 0-7 all measure skill A (near-clones), task 8 measures B, task 9
# measures C, tasks 10-11 are saturated (every model scores ~0.99).
L = np.zeros((12, 3)); L[:8, 0] = 1; L[8, 1] = 1; L[9, 2] = 1
L[:8] += rng.normal(0, 0.1, (8, 3))
names = ["A"] * 8 + ["B", "C", "sat", "sat"]

def score_matrix(model_skills, noise=0.03):
    X = sigmoid(1.5 * L @ model_skills.T) + rng.normal(0, noise, (12, len(model_skills)))
    X[10:] = 0.99 + rng.normal(0, 0.005, (2, len(model_skills)))
    return np.clip(X, 0, 1)

def summary(w):
    return (f"A-cluster {w[:8].sum():.3f} | B {w[8]:.3f} | C {w[9]:.3f} | "
            f"saturated {w[10:].sum():.3f}")

# ---------------------------------------------------------------------------
print("1) 40 diverse models, 12 tasks (8 clones of skill A, B, C, 2 saturated)")
diverse = rng.normal(0, 1, (40, 3))
X = score_matrix(diverse)
print("   uniform           :", summary(np.full(12, 1 / 12)))
for mode in ["keep", "drop"]:
    w, low, _ = backward_task_weights(X, r=0.3, k=3, low_signal=mode)
    print(f"   clone-robust {mode:4s} :", summary(w))
print("   flagged low-signal:", np.array(names)[low])
print("   -> the 8 A-tasks are recognised as clones from scores alone. Saturated\n"
      "      tasks sit together near the origin; 'drop' removes them.\n")

# ---------------------------------------------------------------------------
print("2) Why min_std matters: naive standardization of saturated tasks")
Z_safe, _ = embed_tasks_from_scores(X, k=None, min_std=0.02)
Z_naive, _ = embed_tasks_from_scores(X, k=None, min_std=1e-12)
d = lambda Z, i, j: np.linalg.norm(Z[i] - Z[j])
print(f"   distance between the two saturated tasks: safe {d(Z_safe,10,11):.2f}, "
      f"naive {d(Z_naive,10,11):.2f}")
print("   -> naive z-scoring turns pure noise into a full-size random direction\n"
      "      (distance ~1 = uncorrelated), so each saturated task looks unique.\n")

# ---------------------------------------------------------------------------
print("3) Model population dominated by one family")
# 150 fine-tunes of one base model; fine-tuning moves skills A and B together.
family = (rng.normal(0, 1, (150, 1)) * np.array([1, 1, 0]) * 1.5
          + rng.normal(0, 0.1, (150, 3)))
Xf = score_matrix(np.vstack([diverse[:10], family]))[:10]   # drop saturated tasks
Zd, _ = embed_tasks_from_scores(score_matrix(diverse)[:10], k=3)
print(f"   A-B distance with diverse models only : {d(Zd, 0, 8):.2f}")
for rw in [False, True]:
    w, _, wm = backward_task_weights(Xf, r=0.3, k=3, reweight_models=rw)
    Z, _ = embed_tasks_from_scores(Xf, k=3, model_weights=wm)
    label = "family-dominated, models reweighted" if rw else "family-dominated, plain          "
    extra = f" | family's model weight {wm[10:].sum():.2f} (was {150/160:.2f})" if rw else ""
    print(f"   {label}: A-B distance {d(Z, 0, 8):.2f} | B {w[8]:.3f} | C {w[9]:.3f}{extra}")
print("   -> the family makes A and B look correlated, so task B is treated as a\n"
      "      partial clone of A and loses weight to nothing real. Clone-robust\n"
      "      weights on the models (same tool, transposed) undo much of this.")
