# Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias in Benchmark Aggregation

This readme file is an outcome of the [CENG7880 (Fall 2026)](https://metu-trai.github.io/) project for reproducing a paper which does not have an implementation. See [CENG7880 (Spring 2026) Project List](https://github.com/metu-trai/Projects2026) for a complete list of all paper reproduction projects.

# 1. Introduction

This project reproduces *Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias in Benchmark Aggregation* by Damien Berriaud and Roger Wattenhofer (ETH Zurich) [1]. The paper was published in the Proceedings of the 25th International Conference on Autonomous Agents and Multi-Agent Systems (AAMAS 2026). An extended version with full proofs and appendices is available on arXiv [2]. The paper is theoretical. It proposes axioms for weighting the elements of a finite set in a metric space, constructs weighting functions that satisfy them, and gives Monte Carlo algorithms with accuracy guarantees. It reports no experiments and releases no code.

The goals of this project are therefore to:
1. implement the proposed weighting functions and their estimation algorithms (Algorithms 1–3 of the paper);
2. check numerically that the implementation behaves as the paper's theorems predict;
3. apply the method to a real multi-task benchmark, GLUE [3], and study how clone-robust task weights change model rankings compared with the standard uniform average.

## 1.1. Paper summary

**Problem.** A multi-task benchmark scores a model $m$ on tasks $T_1, \dots, T_n$ and aggregates the scores into one number, usually with a uniform average. If several tasks are near-duplicates, a uniform average gives that kind of task disproportionate influence, which favours models that happen to be good at it. The paper names CoLA [5] and SST-2 [6] in GLUE as an example of significantly similar tasks. The paper asks how to weight the tasks so that similar tasks ("clones") share their weight:

$$
A(T(m)) = \sum_i w_i \, T_i(m),
$$

where the weights $w$ depend only on the tasks and the distances between them, never on the models being evaluated. The same question arises for data points in domain adaptation and for questions in voting advice applications.

**Relation to existing work**

- *Benchmarking as social choice.* Recent work treats each task as a voter and questions the arithmetic mean used by popular benchmarks such as SuperGLUE [7]. It studies alternatives such as other means [8], the Bradley–Terry model, and classical voting rules [9, 10]. Unlike in elections, tasks need not be treated equally, but existing weighted rules choose the weights by hand.
- *Robustness to exact copies.* Nash averaging [11] derives task weights from a zero-sum meta-game and is invariant to adding exact copies. Independence of clones [12] and composition consistency handle cloned alternatives in voting. All of these guarantees break as soon as a copy is slightly perturbed.
- *Approximate clones.* Procaccia et al. [13] proposed clone-robust weights based on Voronoi diagrams. The authors show in the extended version [2] that this weighting is discontinuous at perfect clones, so nearby points can receive very different weights.
- *Task distances.* The paper assumes a distance between tasks is given and points to the literature on task and dataset embeddings, e.g., Task2Vec [14], optimal-transport dataset distances [15] and Wasserstein task embeddings [16].

**Contributions of the Paper**

1. A formal definition of *weighting functions* on a metric space $(E, d)$ and a set of axioms (positivity, symmetry, fairness among approximate clones, continuity, and locality under addition of clones) that generalise the uniform weighting of the discrete metric.
2. A counterexample showing that the most intuitive clone-proofness axiom (class continuity) is incompatible with symmetry plus fairness among approximate clones, which motivates weaker replacements.
3. A *local voting* construction $g_r$ in Euclidean space, and mixtures $f_\nu$ over radii, proven to satisfy all retained axioms (Theorems 1 and 2).
4. Monte Carlo estimators with explicit $(\varepsilon, \delta)$ accuracy guarantees (Theorems 3 and 4), a sketch of a faster sample-reuse scheme, and a discussion of extensions to pseudo-metrics and non-Euclidean spaces.

# 2. The method and my interpretation

## 2.1. The original method

### 2.1.1. Weighting functions

Let $(E, d)$ be a metric space and $\mathcal{P}(E)$ the set of its non-empty finite subsets. A weighting function maps each finite set to a probability distribution over its elements:

$$
f : S \in \mathcal{P}(E) \mapsto p_S \in \Delta(S), \qquad \Delta(S) = \Big\{ p : S \to \left[0, 1\right] \;\Big|\; \sum_{x \in S} p(x) = 1 \Big\}
$$

Under the discrete metric ($\rho(x,y) = 1$ if $x \neq y$, else $0$), the maximum entropy principle gives the uniform weighting $\mathcal{U}(S)(x) = 1/|S|$. The axioms below generalise its properties.

### 2.1.2. Axioms

- **Axiom 1 (Positivity).** $f(S)(x) > 0$ for every $S$ and $x \in S$.
- **Axiom 2 (Symmetry).** For every self-isometry $\sigma_S : S \to S$, $f(S)(x) = f(S)(\sigma_S(x))$.
- **Axiom 3 (Uniform Clone Fairness).** For all $\varepsilon > 0$ there is $\delta > 0$ such that, for every $S$ and $x, y \in S$ with $d(x,y) \le \delta$, $|f(S)(x) - f(S)(y)| \le \varepsilon$.

Sets of equal size are compared with the transport distance

$$d_\Pi(X, Y) = \min_{\pi \in \mathrm{Bij}(Y,X)} \max_{y \in Y} d(y, \pi(y)),$$

and $\Pi(Y, X)$ denotes the bijections achieving the minimum.

- **Axiom 4 (Uniform Individual Continuity).** For all $\varepsilon > 0$ and $k \in \mathbb{N}$ there is $\delta > 0$ such that, for all $X, Y$ with $|X| = |Y| = k$ and $d_\Pi(X,Y) \le \delta$, $\max_{x \in X} |f(X)(x) - f(Y)(\pi^{-1}(x))| \le \varepsilon$ for $\pi \in \Pi(Y, X)$.
- **Axiom 5 (Class Continuity), rejected.** Allowing surjections $\pi : Y \to X$ extends $d_\Pi$ to sets of different sizes, and each $\pi^{-1}(x)$ is a class of clones of $x$. The axiom asks that $\big|f(X)(x) - \sum_{y \in \pi^{-1}(x)} f(Y)(y)\big| \le \varepsilon$. The paper constructs a family of four-point sets in $\mathbb{R}^3$ on which Axioms 2 and 5 force weights $1/4$ and $1/8$ on arbitrarily close points (and $1/4$ vs. $1/6$ on nearly identical sets), violating Axiom 3. Axiom 5 is therefore dropped.
- **Axiom 6 (Uniform $\alpha$-Locality under Addition of Clones).** For all $\varepsilon > 0$ there is $\delta > 0$ such that, for every $S$, $x \in S$ and $x' \notin S$ with $d(x,x') \le \delta$, and every $z \in S$ with $d(x,z) \ge \alpha$: $|f(S)(z) - f(S \cup \{x'\})(z)| \le \varepsilon$.

$\mathcal{R}_\alpha(E, d)$ denotes the set of weighting functions satisfying Axioms 1, 2, 3, 4 and 6 with parameter $\alpha$.

### 2.1.3. Local voting construction

In Euclidean space $(\mathbb{R}^n, d_2)$, let $B_r(x) = \{ y : d(x,y) < r \}$ and $B_r(S) = \bigcup_{x \in S} B_r(x)$. Each point $z \in B_r(S)$ is a voter that splits one vote equally among the elements of $S$ within distance $r$:

$$
g_{r,S,x}(z) = \frac{\mathbb{1}_{B_r(x)}(z)}{\sum_{y \in S} \mathbb{1}_{B_r(y)}(z)}
$$

Votes are aggregated with the Lebesgue measure $\mu$:

$$
g_r(S)(x) = \frac{1}{\mu(B_r(S))} \int_{B_r(S)} g_{r,S,x}(z) \, d\mu(z)
$$

Equivalently, the balls partition space into cells; a cell covered by $c$ balls gives $1/c$ to each of its centres, and each cell counts in proportion to its volume.

- **Theorem 1.** For every $r > 0$, $g_r \in \mathcal{R}_{2r}(\mathbb{R}^n, d_2)$.
- **Theorem 2.** For every probability density $\nu$ on $\left[0, \alpha\right]$, the mixture $f_\nu(S) = \int_0^\alpha \nu(r) \, g_r(S) \, dr$ belongs to $\mathcal{R}_{2\alpha}(\mathbb{R}^n, d_2)$.

### 2.1.4. Estimation algorithms

Exact computation is likely intractable (up to $O(2^{|S|})$ cells, and union-of-balls volumes are hard), so the paper uses Monte Carlo estimation. In this section $\delta$ denotes a failure probability.

**Algorithm 1 (all weights of $g_r(S)$):**

<p align="center">
  <img width="696" height="529" alt="Alg1" src="https://github.com/user-attachments/assets/e48ba386-6941-42d7-b89d-87d0b97c01d1" /><br>
  <em> Algorithm 1: Monte-Carlo estimation for unbiased estimation of local voting factor.</em>
</p>

For each $x \in S$: precompute the neighbours $B_{2r}(x) \cap S$; draw $z_1, \dots, z_k \sim \mathrm{Unif}(B_r(x))$; let $c_i$ be the number of neighbours within distance $r$ of $z_i$; set $\widehat{N}_x = \frac{1}{k} \sum_i 1/c_i$. Output $\widehat{g}_r(S)(x) = \widehat{N}_x / \sum_{y \in S} \widehat{N}_y$. By Theorem 3, every estimate is within $\varepsilon$ of $g_r(S)(x)$ with probability at least $1 - \delta$ if

$$
k \ge \frac{(|S|^2 - 1)^2}{2 \varepsilon^2 |S|^2} \ln \frac{2|S|}{\delta}.
$$

The runtime is $O(nk|S|^2)$, and $k$ does not depend on the dimension $n$.

**Algorithm 2 (a single weight $g_r(S)(x)$):** 

<p align="center">
  <img width="697" height="657" alt="Alg2" src="https://github.com/user-attachments/assets/f1051de3-a736-45c6-8d96-b542423c4312" /><br>
  <em> Algorithm 2: ApproxUnion algorithm for high-probability accuracy guarantee.</em>
</p>

Estimate $\widehat{N}_x$ with $k = \big\lceil \frac{8(|S|-1)^2}{\varepsilon^2 |S|^2} \ln \frac{4}{\delta} \big\rceil$ samples; run ApproxUnion [4] on the balls with accuracy $\varepsilon/4$, $t = \lceil \ln(2/\delta) \rceil$ times, and take the median $\widehat{U}$; return $\widehat{N}_x / \widehat{D}$ with $\widehat{D} = \widehat{U} / \mathrm{vol}(B_r(x))$. The runtime is $O(n|S| \varepsilon^{-2} \ln \delta^{-1})$.

**Algorithm 3 (all weights of $f_\nu(S)$):** 

<p align="center">
  <img width="697" height="475" alt="Alg3" src="https://github.com/user-attachments/assets/f4f6cec2-e5fa-4dbb-8c26-138533c55b1f" /><br>
  <em> Algorithm 3: Naive Monte-Carlo estimation method for explicit confidence and precision bounds.</em>
</p>

Draw radii $r_1, \dots, r_M \sim \nu$, run Algorithm 1 for each radius, and average the estimates. By Theorem 4, accuracy $\varepsilon$ with probability at least $1 - \delta$ holds for

$$
M \ge \frac{8}{\varepsilon^2} \ln \frac{4|S|}{\delta}, \qquad k \ge \frac{2(|S|^2 - 1)^2}{\varepsilon^2 |S|^2} \ln \frac{4|S|M}{\delta}
$$

The runtime is $O(Mnk|S|^2)$. The paper also sketches a sample-reuse scheme across radii (with an expected cost of about $O(k|S|(M + |S| n^2 \log M))$) but leaves its rigorous analysis to future work.

## 2.2. My interpretation

The following points are not fully specified in the paper. The choices below will indicate my orientation:

1. **Task distance.** The paper assumes a suitable metric is given and leaves its choice to the practitioner. Since the construction requires points in $\mathbb{R}^n$, each GLUE task must be embedded as a vector. Therefore, I suspect that there is going to be an embedding step to transform each task in a benchmark into a shared metric space. The paper mentions some background literature on this part, so what I'll be doing is to follow the task embedding methods mentioned. The paper selects the Euclidean space in its theoretical descriptions for ease of explanation, which will most likely be the direction of this project to replicate
2. **Choice of $r$ and $\nu$.** The paper gives no guidance. When $r$ is much smaller than the pairwise distances, the balls are disjoint and $g_r$ is uniform; when $r$ is much larger, the balls nearly coincide and $g_r$ again approaches uniform. Informative weights therefore require $r$ on the scale of the pairwise distances. This may lead to some experiments with different values for $r$, $\nu$ and $\alpha$.
3. **Uniform sampling in a ball.** Not described in the paper. A point is drawn uniformly from $B_r(x) \subset \mathbb{R}^n$ as $x + r \, U^{1/n} \, g / \lVert g \rVert$, with $g \sim \mathcal{N}(0, I_n)$ and $U \sim \mathrm{Unif}(0,1)$.
4. **Open vs. closed balls.** The definition of $g_r$ uses open balls ($<$), while the algorithms count centres with $d_2(z_i, y) \le r$. The boundary has measure zero, so the choice does not affect the result; the closed version also guarantees $c_i \ge 1$, since $x$ itself is always counted.
5. **ApproxUnion.** Algorithm 2 relies on the ApproxUnion algorithm of Bringmann and Friedrich [4], which the paper cites, but does not describe.
6. **Sample reuse.** The concrete sample-reuse algorithm is only described in the extended version [2]. This algorithm will also be tested in this project, if time allows.

# 3. Experiments and results

## 3.1. Experimental setup

**Original paper.** The paper contains no experiments; its results are theorems and algorithms with proven guarantees. There are therefore no reported numbers to compare against, and the experiments below were designed for this project to test the paper's claims.

**Synthetic validation.**

- *Exact ground truth in one dimension.* In $\mathbb{R}^1$ the balls are intervals, so $g_r(S)$ can be computed exactly by sorting interval endpoints; the Monte Carlo estimates are compared against these exact values.
- *Symmetry.* Symmetric configurations (e.g., vertices of an equilateral triangle or of a square) should receive equal weights (Axiom 2).
- *Clone injection.* Adding near-copies of one point should split its weight among the clones while leaving the weights of distant points nearly unchanged (Axioms 3 and 6).
- *Accuracy vs. sample size.* The estimation error should decrease as $1/\sqrt{k}$ and stay below the bounds of Theorems 3 and 4.
- *Cost.* Runtime and accuracy of Algorithms 1 and 2 are compared as $|S|$ grows.

**GLUE study.**

- *Data.* Per-task scores of the models on the GLUE leaderboard [3] are used instead of running models, since GLUE test labels are private and the weighting only needs the task scores.
- *Weights.* Each of the nine GLUE tasks is embedded as described in Section 2.2, and the task weights are computed with $f_\nu$.
- *Comparison.* Model rankings under the official uniform average are compared with rankings under the clone-robust weights.
- *Robustness test.* A noisy duplicate of one task is added to the benchmark, and the change in ranking under both aggregation rules is measured.

## 3.2. Running the code

The implementation is in `clone_robust_weights/`. It only needs standard scientific Python packages and spaCy's medium English word vectors (used for the text embedding of the MMLU subjects):

```bash
pip install numpy scipy pandas matplotlib spacy
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
cd clone_robust_weights
```

| File | Role |
|---|---|
| `clone_weights.py` | Core library: Monte Carlo estimators of $g_r$ (Algorithm 1) and $f_\nu$ with $\nu = \mathrm{Unif}[0, \alpha]$ (Algorithm 3), and the exact $g_r$ in one dimension. |
| `sanity_axioms.py` | Synthetic checks of the axioms and theorems in $\mathbb{R}^2$ (and $\mathbb{R}^1$). |
| `demo.py`, `demo_backward.py` | Small illustrative demos (toy benchmark, continuity, multi-scale weights, effect of dimension; score-based task embeddings). |
| `mmlu_data.py` | Downloads and caches HELM MMLU v1.13.0 (57 subjects × 79 models, plus all 14,042 test questions) into `data/`. |
| `task_embedding.py` | Text ("forward") embedding of a task: SIF-weighted spaCy word vectors over a description and sample questions, then a fixed 8-d PCA. |
| `backward_embedding.py` | Score-based ("backward") embedding of a task from the models' scores on it. |
| `mmlu_experiment.py` | MMLU study: base weights, clone sweeps, adversarial cloning, radius sensitivity. |
| `encoder_quality.py` | Effect of embedding quality on robustness. |

The experiments are run in this order. The data is already cached in `data/`, so `mmlu_data.py` only has to be run if it is deleted. All outputs (CSV, JSON, logs and figures) are written to `results/`.

```bash
python sanity_axioms.py      # synthetic axiom checks, ~30 s
python demo.py               # optional toy demos
python demo_backward.py      # optional score-based embedding demos
python mmlu_data.py          # optional, re-downloads HELM MMLU into data/
python mmlu_experiment.py    # MMLU study, ~25–40 min on 4 CPUs
python encoder_quality.py    # embedding-quality study, ~5 min on 4 CPUs
```

The main entry points of the library are:

```python
from clone_weights import clone_weights, clone_weights_multiscale

w  = clone_weights(S, r=1.0, k=20_000)                         # g_r(S), Algorithm 1
wf = clone_weights_multiscale(S, alpha=1.0, n_radii=32, k=5_000)  # f_nu(S), nu = Unif[0, alpha], Algorithm 3
```

where `S` is an $(|S|, n)$ array of embedded tasks. Seeds are fixed in all scripts, so the numbers below are reproducible.

## 3.3. Results

### 3.3.1. Synthetic validation

`sanity_axioms.py` checks the axioms on small point sets in $\mathbb{R}^2$ with $r = 1$ and $k = 40{,}000$ samples per point (Monte Carlo standard error about $0.003$; weights are called equal if they differ by less than $0.015$). All 12 checks pass (`results/sanity_axioms.log`):

| Check | Measured result |
|---|---|
| Axiom 1 (positivity) | Minimum weight $0.0209$ over 22 points, 20 of which are tight clones. |
| Axiom 2 (symmetry) | Equilateral triangle $(0.333, 0.334, 0.333)$; square $0.25$ each; mirror pairs on a line $(0.272, 0.228, 0.228, 0.272)$. |
| Axiom 3 (clone fairness) | Weight gap between two points falls $0.037 \to 0.016 \to 0.004 \to 0.001$ as their distance falls $0.5 \to 0.2 \to 0.05 \to 0.01$. |
| Axiom 4 (continuity) | Largest weight change falls $0.049 \to 0.011 \to 0.006 \to 0.001$ as the perturbation falls $0.3 \to 0.1 \to 0.03 \to 0.01$. |
| Axiom 6 (locality) | Adding a perfect clone leaves the weights of points more than $2r$ away unchanged: $(0.193, 0.187, 0.190)$ before and after. |
| Clone-proofness, isolated task | With 0, 1, 3, 10 and 30 copies, the class weight stays at $0.331$–$0.332$. Under uniform weights it would grow from $0.25$ to $0.91$. |
| Clone-proofness, task with a near neighbour | Class weight grows $0.215 \to 0.278$ with 30 clones, below the cap $\mathrm{vol}(B_r(x))/\mathrm{vol}(B_r(S)) = 0.282$; the far group moves $0.570 \to 0.569$. Uniform: $0.20 \to 0.89$. |
| Monte Carlo vs. exact (1-D) | Largest absolute error $0.0002$ against the exact interval computation ($k = 200{,}000$). |
| $f_\nu$ (Theorem 2), $\nu = \mathrm{Unif}[0, 2]$ | Triangle weights $(0.333, 0.334, 0.333)$; class weight of an isolated task with 0 vs. 10 clones $0.324$ vs. $0.333$. |

<p align="center">
  <img src="clone_robust_weights/results/sanity_axioms.png" alt="Synthetic sanity checks" /><br>
  <em>Left: continuity and $2r$-locality as an extra task slides away from a task at the origin ($r = 1$). Right: total weight of a task plus its clones when the task has one near neighbour.</em>
</p>

The near-neighbour case is worth pointing out. The clones do gain some weight, because together they win more of the overlap region they share with the neighbouring distinct task. This is consistent with the paper: it rejects the stronger class continuity (Axiom 5) and only asks for locality (Axiom 6). The gain is bounded by the task's own ball, however many clones are added, and points further than $2r$ away are unaffected.

### 3.3.2. Real benchmark: HELM MMLU

**Setup.** Instead of GLUE, the study uses MMLU, whose 57 subjects contain obvious families of near-duplicate tasks (e.g. the three high-school history subjects). Per-subject accuracies of 79 models are taken from the public HELM MMLU release v1.13.0, together with the 14,042 test questions.

- *Text embedding (main).* Each subject is represented by a one-line description and 40 sampled test questions, encoded with SIF-weighted pretrained word vectors (spaCy `en_core_web_md`), with the common component removed and L2 normalisation. The Euclidean distance between unit vectors, $\sqrt{2 - 2\cos}$, is monotone in the cosine distance, so we stay in the Euclidean setting of Theorems 1–2. A fixed 8-d PCA (80% of the variance) is fit once on the 57 original subjects and treated as part of the encoder, so adding clones never moves existing tasks. A sentence-transformer could not be downloaded in the environment used, but any text encoder can be plugged in via `TaskEncoder(embed_fn=...)`.
- *Score-based embedding (secondary).* Each subject is embedded from the models' standardised scores on it (so distance is $\sqrt{1 - \rho}$ with $\rho$ the correlation across models), reduced to 3 dimensions.
- *Weights.* $f_\nu$ with $\nu = \mathrm{Unif}[0, 1]$, estimated with Algorithm 3 using $M = 24$ radii and $k = 3{,}000$ samples per point and radius. $\alpha = 1$ sits between the median nearest-neighbour distance ($0.38$) and the median pairwise distance ($1.31$). For the score-based embedding $\alpha = 0.6$.
- *Comparison.* Leaderboards are compared with Kendall's $\tau$.

**Weights on the original suite.** With the text embedding, the weights range from $0.0116$ to $0.0237$ (uniform: $1/57 = 0.0175$), a max/min ratio of $2.04$. The most weight goes to human aging ($0.0237$), formal logic ($0.0234$), global facts ($0.0228$) and prehistory ($0.0222$). The least goes to high-school European history ($0.0116$), high-school world history ($0.0119$), philosophy ($0.0119$), jurisprudence ($0.0125$), logical fallacies ($0.0128$), high-school US history ($0.0130$), college biology ($0.0138$) and high-school biology ($0.0141$), i.e. MMLU's own near-duplicate families. The nearest neighbours in the embedding are sensible (high-school mathematics → elementary mathematics and statistics; college physics → high-school physics and electrical engineering; US history → world and European history).

<p align="center">
  <img src="clone_robust_weights/results/mmlu_weights.png" width="500" alt="MMLU weights" /><br>
  <em>Clone-robust weights of the 57 MMLU subjects (text embedding, $f_\nu$); the dashed line is the uniform weight $1/57$.</em>
</p>

The leaderboard barely changes: $\tau = 0.995$ between uniform and clone-robust aggregation, the top 10 is identical, 69 of the 79 models keep their rank and no model moves by more than two places. MMLU subjects are strongly correlated across models, so reweighting only reshuffles models that were already very close. The score-based embedding gives more uneven weights (max/min ratio $7.0$, with human sexuality alone at $0.073$) and changes the ranking more ($\tau = 0.954$; e.g. DeepSeek v3 overtakes Claude 3.5 Sonnet (20241022) for first place). The rest of this section uses the text embedding.

**Clone injection.** $k$ clones are added to one subject at a time, and results are averaged over all 57 choices of subject. Two kinds of clones are used:

- *exact:* identical text and identical scores;
- *paraphrase:* a reworded description and a different sample of the subject's questions, with scores resampled binomially with the subject's test size (as if it were a fresh test split).

Leaderboard stability is measured by Kendall's $\tau$ between the leaderboard on the augmented suite and the original leaderboard under the same aggregation rule (`results/mmlu_clone_sweep.csv`):

| clones $k$ | uniform, exact | clone-robust, exact | uniform, paraphrase | clone-robust, paraphrase |
|---|---|---|---|---|
| 1 | 0.996 | 1.000 | 0.994 | 0.996 |
| 5 | 0.981 | 0.999 | 0.979 | 0.991 |
| 10 | 0.963 | 0.999 | 0.962 | 0.986 |
| 20 | 0.937 | 0.998 | 0.935 | 0.979 |
| 40 | 0.901 | 0.998 | 0.899 | 0.972 |

In the worst case over subjects, at $k = 40$, $\tau$ drops to $0.779$ under uniform weights, compared with $0.995$ (exact) and $0.899$ (paraphrase) under clone-robust weights. The total weight captured by the cloned subject and its clones (initially $0.018$) is:

| clones $k$ | uniform | clone-robust, exact | clone-robust, paraphrase |
|---|---|---|---|
| 5 | 0.097 | 0.023 | 0.054 |
| 10 | 0.164 | 0.024 | 0.075 |
| 20 | 0.273 | 0.025 | 0.103 |
| 40 | 0.423 | 0.026 | 0.139 |

**Adversarial cloning.** For each model, an adversary chooses the one subject whose 20 paraphrased clones improve that model's rank the most (`results/mmlu_adversarial.csv`):

| | uniform | clone-robust |
|---|---|---|
| mean rank gained | 6.2 | 2.5 |
| median rank gained | 6 | 2 |
| largest gain | 15 places (Amazon Nova Lite, 34 → 19) | 8 places (Claude Instant 1.2) |
| models that can reach the top 5 (5 already there) | 11 | 7 |
| models that can reach first place | 4 | 3 |

The top four models are within about one point of each other, so under either rule a cloner can swap them.

<p align="center">
  <img src="clone_robust_weights/results/mmlu_clones.png" alt="MMLU clone experiments" /><br>
  <em>Left: leaderboard stability as clones are added. Middle: weight captured by the cloned subject. Right: best rank each model can reach when the adversary chooses which subject to clone 20 times.</em>
</p>

**Radius sensitivity.** The same experiment with 20 paraphrased clones, for several $\alpha$ (`results/mmlu_radius_sensitivity.csv`). "Class inflation" is the weight of the cloned subject plus its clones divided by the subject's original weight; under uniform weights it is $15.5\times$.

| $\alpha$ | weight max/min | $\tau$ vs. uniform (original suite) | mean $\tau$ after 20 clones | class inflation (mean / max) |
|---|---|---|---|---|
| 0.25 | 1.16 | 0.999 | 0.956 | 11.2× / 14.9× |
| 0.5 | 1.43 | 0.998 | 0.970 | 8.0× / 12.4× |
| 1.0 | 2.04 | 0.995 | 0.979 | 6.0× / 9.9× |
| 2.0 | 2.08 | 0.996 | 0.980 | 5.8× / 9.0× |

Small radii treat paraphrases as distinct tasks and the weights approach uniform. The gains flatten after $\alpha \approx 1$, close to the median pairwise distance, as anticipated in Section 2.2.

**Embedding quality.** Paraphrased clones are only partly neutralised, so `encoder_quality.py` varies the quality of the embedding (the number of sample questions per subject) with everything else fixed. 20 paraphrased clones are added to each of 19 subjects (every third one), $\alpha = 1$. The "tightness" is the median distance from a subject to its paraphrases divided by its distance to the nearest different subject (`results/encoder_quality.csv`):

| questions per subject | tightness | class inflation | mean $\tau$ |
|---|---|---|---|
| 5 | 1.12 | 9.7× | 0.959 |
| 15 | 0.81 | 7.8× | 0.969 |
| 40 | 0.49 | 5.9× | 0.978 |
| 100 | 0.21 | 3.5× | 0.989 |
| uniform weights | – | 15.5× | – |

The protection degrades smoothly with tightness: as long as paraphrases land closer to their original than distinct tasks do, they share weight.

**Note on the accuracy guarantees.** The sample sizes used here are chosen empirically and are far below the bounds of Theorems 3 and 4. For $|S| = 57$, $\varepsilon = 0.01$ and $\delta = 0.05$, Theorem 4 asks for $M \ge 6.7 \times 10^5$ radii and $k \ge 1.4 \times 10^9$ samples per point and radius, against $M = 24$ and $k = 3{,}000$ used here. The bounds are worst-case (union bounds over all $|S|$ weights, giving $k \propto |S|^2$); in practice the 1-D comparison above shows errors of $2 \times 10^{-4}$ with far fewer samples.

# 4. Conclusion

The paper is purely theoretical, so this project had no reported numbers to match. Instead, it implemented the local voting weights $g_r$ and their mixture $f_\nu$ with the paper's Monte Carlo estimators (Algorithms 1 and 3) and checked the claims numerically.

On synthetic data, the implementation behaves as Theorems 1 and 2 predict: all axioms that the paper retains (positivity, symmetry, clone fairness, continuity and $2r$-locality) hold within Monte Carlo error, the estimator matches the exact one-dimensional weights to $2 \times 10^{-4}$, and an isolated task keeps the same total weight whether it has 0 or 30 copies. When a cloned task has a nearby distinct neighbour, the clones gain some weight from the shared region, but only up to the volume of the task's own ball. This is the expected consequence of the paper dropping class continuity (Axiom 5) in favour of locality (Axiom 6).

On MMLU, the clone-robust weights identify the benchmark's own near-duplicate subject families and down-weight them, but the leaderboard itself hardly changes ($\tau = 0.995$, same top 10), because the subjects are strongly correlated across models. The value of the method appears when the benchmark is manipulated: 40 exact clones of one subject leave the clone-robust leaderboard essentially unchanged ($\tau = 0.998$ compared with $0.901$ under the uniform average), and an adversary who picks the best subject to clone gains on average 2.5 places instead of 6.2.

The main practical lesson is that the guarantees are only as good as the task embedding. Exact clones are neutralised almost completely, while paraphrased clones still inflate their subject's weight about $6\times$ (compared with $15.5\times$ under uniform weights), and this factor depends directly on how close the embedding places paraphrases relative to genuinely different tasks. Choosing the metric, which the paper leaves to the practitioner, is therefore the most important design decision in practice, together with the radius scale ($\alpha$ near the median pairwise distance worked best here). A stronger frozen text encoder, or one trained to bring paraphrases together, is the most promising direction for improvement. Finally, the Theorem 3–4 sample bounds are very conservative in practice; the approximation-based Algorithm 2 and the sample-reuse scheme were not implemented and remain open for future work.

# 5. References

1. D. Berriaud and R. Wattenhofer. Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias in Benchmark Aggregation. In *Proc. AAMAS 2026*, pp. 2270–2278. https://doi.org/10.65109/MJWJ6521
2. D. Berriaud and R. Wattenhofer. Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias for Benchmark Aggregation (extended version). arXiv:2502.03576, 2025. https://doi.org/10.48550/arXiv.2502.03576
3. A. Wang, A. Singh, J. Michael, F. Hill, O. Levy, and S. R. Bowman. GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. 2019. https://doi.org/10.48550/arXiv.1804.07461 — Leaderboard: https://gluebenchmark.com/leaderboard
4. K. Bringmann and T. Friedrich. Approximating the volume of unions and intersections of high-dimensional geometric objects. *Computational Geometry* 43(6), 2010. https://doi.org/10.1016/j.comgeo.2010.03.004
5. A. Warstadt, A. Singh, and S. R. Bowman. Neural Network Acceptability Judgments. *TACL* 7, 2019. https://doi.org/10.1162/tacl_a_00290
6. R. Socher et al. Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. In *Proc. EMNLP 2013*. https://aclanthology.org/D13-1170/
7. A. Wang et al. SuperGLUE: A Stickier Benchmark for General-Purpose Language Understanding Systems. 2020. https://doi.org/10.48550/arXiv.1905.00537
8. S. Tatiana and M. Valentin. How not to Lie with a Benchmark: Rearranging NLP Leaderboards. 2021. https://doi.org/10.48550/arXiv.2112.01342
9. M. Rofin et al. Vote'n'Rank: Revision of Benchmarking with Social Choice Theory. In *Proc. EACL 2023*. https://doi.org/10.18653/v1/2023.eacl-main.48
10. P. Colombo, N. Noiry, E. Irurozki, and S. Clémençon. What are the best systems? New perspectives on NLP Benchmarking. 2022. https://doi.org/10.48550/arXiv.2202.03799
11. D. Balduzzi, K. Tuyls, J. Perolat, and T. Graepel. Re-evaluating Evaluation. 2018. https://doi.org/10.48550/arXiv.1806.02643
12. T. N. Tideman. Independence of clones as a criterion for voting rules. *Social Choice and Welfare* 4(3), 1987. https://doi.org/10.1007/BF00433944
13. A. D. Procaccia, B. Schiffer, and S. Zhang. Clone-Robust AI Alignment. 2025. https://doi.org/10.48550/arXiv.2501.09254
14. A. Achille et al. Task2Vec: Task Embedding for Meta-Learning. 2019. https://doi.org/10.48550/arXiv.1902.03545
15. D. Alvarez-Melis and N. Fusi. Geometric Dataset Distances via Optimal Transport. 2020. https://doi.org/10.48550/arXiv.2002.02923
16. X. Liu, Y. Bai, Y. Lu, A. Soltoggio, and S. Kolouri. Wasserstein Task Embedding for Measuring Task Similarities. 2022. https://doi.org/10.48550/arXiv.2208.11726

# Contact

Burak Hocaoğlu - burak.hocaoglu@metu.edu.tr
