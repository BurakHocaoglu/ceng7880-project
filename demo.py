"""Toy demos for clone_weights.py. Run:  python demo.py"""
import numpy as np

from clone_weights import clone_weights, clone_weights_multiscale, exact_weights_1d

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(42)
r = 1.0

# ---------------------------------------------------------------------------
print("1) Ten near-duplicate tasks vs one distinct task (R^2, r = 1)")
clones = rng.normal(0.0, 0.05, size=(10, 2))       # tight cluster near origin
distinct = np.array([[3.0, 0.0]])                    # > 2r away from the cluster
S = np.vstack([clones, distinct])
w = clone_weights(S, r)
print("   uniform weights      :", np.full(len(S), 1 / len(S)))
print("   clone-robust weights :", w)
print(f"   cluster total = {w[:10].sum():.3f}, distinct task = {w[10]:.3f}")
print("   -> the 10 clones share roughly what one task would get (a bit more than\n"
      "      0.5 because they are near-clones, not exact copies).\n")

# ---------------------------------------------------------------------------
print("2) Aggregating a benchmark with those 11 tasks")
# Model A is great at the cloned skill, model B at the distinct one.
scores = {
    "model A": np.r_[np.full(10, 0.90), 0.40],
    "model B": np.r_[np.full(10, 0.60), 0.95],
}
for name, s in scores.items():
    print(f"   {name}: plain mean = {s.mean():.3f}   clone-robust mean = {s @ w:.3f}")
print("   -> the plain mean lets 10 copies of one skill decide the winner.\n")

# ---------------------------------------------------------------------------
print("3) Continuity: slide one extra task from the clone cluster to far away")
base = np.array([[0.0, 0.0], [5.0, 0.0]])            # two independent tasks
for dist in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]:
    S3 = np.vstack([base, [[dist + 1e-9, 0.0]]])
    w3 = clone_weights(S3, r)
    print(f"   extra task at distance {dist:4.2f}: weights (origin, far, extra) = {w3}")
print("   -> at distance 0 it splits the origin's weight in half and the far task\n"
      "      keeps its 0.5 (adding a clone does not disturb distant tasks: locality).\n"
      "      Past 2r it is a fully independent task; in between the change is smooth.\n")

# ---------------------------------------------------------------------------
print("4) Multi-scale weights f_nu with radii ~ Uniform[0, 2]")
S4 = np.array([[0.0, 0.0], [0.3, 0.0], [1.5, 0.0], [4.0, 0.0]])
print("   points on a line at 0, 0.3, 1.5, 4.0")
for rr in [0.25, 1.0, 2.0]:
    print(f"   g_r, r = {rr:4.2f}           :", clone_weights(S4, rr))
print("   f_nu, nu = U[0, 2]       :", clone_weights_multiscale(S4, alpha=2.0))
print("   -> small r treats tasks as (almost) distinct, large r merges more; f_nu\n"
      "      averages over scales instead of committing to one threshold.\n")

# ---------------------------------------------------------------------------
print("5) Sanity check: Monte Carlo vs exact in 1-D")
pts = np.array([0.0, 0.1, 0.15, 1.2, 3.0])
print("   exact :", exact_weights_1d(pts, r))
print("   MC    :", clone_weights(pts[:, None], r, k=100_000))
print()

# ---------------------------------------------------------------------------
print("6) Caveat: dimension changes what 'close' means")
print("   Ten tasks at pairwise distance ~0.3 plus one far task, r = 1.")
for n in [2, 10, 100]:
    c = rng.normal(size=(10, n))
    c *= 0.3 / np.sqrt(2) / np.linalg.norm(c, axis=1, keepdims=True)  # pairwise ~0.3
    far = np.zeros((1, n)); far[0, 0] = 10.0
    w6 = clone_weights(np.vstack([c, far]), r, k=5_000)
    print(f"   n = {n:3d}: cluster total = {w6[:10].sum():.3f}, far task = {w6[10]:.3f}")
print("   -> in high dimension, ball overlaps shrink fast, so the same distance\n"
      "      stops counting as 'clone'. Clone scale is roughly r / sqrt(n): pick r\n"
      "      relative to the embedding's dimension, or reduce dimension first.")
