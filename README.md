# Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias in Benchmark Aggregation

This readme file is an outcome of the [CENG7880 (Fall 2026)](https://metu-trai.github.io/) project for reproducing a paper which does not have an implementation. See [CENG7880 (Spring 2026) Project List](https://github.com/metu-trai/Projects2026) for a complete list of all paper reproduction projects.

# 1. Introduction

This project reproduces *Clone-Robust Weights in Metric Spaces: Handling Redundancy Bias in Benchmark Aggregation* by Damien Berriaud and Roger Wattenhofer (ETH Zurich) [1]. The paper was published in the Proceedings of the 25th International Conference on Autonomous Agents and Multi-Agent Systems (AAMAS 2026). An extended version with full proofs and appendices is available on arXiv [2]. The paper is theoretical. It proposes axioms for weighting the elements of a finite set in a metric space, constructs weighting functions that satisfy them, and gives Monte Carlo algorithms with accuracy guarantees. It reports no experiments and releases no code.

The goals of this project are therefore to:
1. implement the proposed weighting functions and their estimation algorithms (Algorithms 1–3 of the paper);
2. check numerically that the implementation behaves as the paper's theorems predict;
3. apply the method to a real multi-task benchmark and study how clone-robust task weights change model rankings compared with the standard uniform average.

## 1.1. Paper summary

**Problem.** A multi-task benchmark scores a model $m$ on tasks $T_1, \dots, T_n$ and aggregates the scores into one number, usually with a uniform average. If several tasks are near-duplicates, a uniform average gives that kind of task disproportionate influence, which favours models that happen to be good at it. The paper names CoLA [5] and SST-2 [6] in GLUE[3] as an example of significantly similar tasks. The paper asks how to weight the tasks so that similar tasks ("clones") share their weight:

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
f : S \in \mathcal{P}(E) \mapsto p_S \in \Delta(S), \qquad \Delta(S) = \Big\\{ p : S \to \left[0, 1\right] \;\Big|\; \sum_{x \in S} p(x) = 1 \Big\\}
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
- **Axiom 5 (Class Continuity), rejected.** Allowing surjections $\pi : Y \to X$ extends $d_\Pi$ to sets of different sizes, and each $\pi^{-1}(x)$ is a class of clones of $x$. The axiom asks that $\big|f(X)(x) - \sum_{y \in \pi^{-1}(x)} f(Y)(y)\big| \le \varepsilon$. However, in the paper, it is shown that a weighting can comply with Axioms 2 and 5, but violate Axiom 3 due to the strictness in the definition of Axiom 5. This issue is mitigated with a relaxation on Axiom 5, which brings us to Axiom 6.
- **Axiom 6 (Uniform $\alpha$-Locality under Addition of Clones).** For all $\varepsilon > 0$ there is $\delta > 0$ such that, for every $S$, $x \in S$ and $x' \notin S$ with $d(x,x') \le \delta$, and every $z \in S$ with $d(x,z) \ge \alpha$: $|f(S)(z) - f(S \cup \{x'\})(z)| \le \varepsilon$.

$\mathcal{R}_{\alpha}(E, d)$ denotes the set of weighting functions satisfying Axioms 1, 2, 3, 4 and 6 with parameter $\alpha$. The main question is whether this set is empty or not, when $\alpha$ is positive.

### 2.1.3. Local voting construction

The authors of this study selects Euclidean spaces as embedding of interest and leave the more general spaces as a future work. In Euclidean space $(\mathbb{R}^n, d_2)$, let $B_r(x) = \{ y : d(x,y) < r \}$ and $B_r(S) = \bigcup_{x \in S} B_r(x)$. Each point $z \in B_r(S)$ is a voter that splits one vote equally among the elements of $S$ within distance $r$:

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

The runtime is $O(Mnk|S|^2)$. The paper also sketches a sample-reuse scheme across radii, with an expected cost of about $O(k|S|(M + |S| n^2 \log M))$, but leaves its rigorous analysis to future work.

## 2.2. My interpretation

The following points are not fully specified in the paper. The choices below will indicate my orientation:

1. **Task distance.** The paper assumes a suitable metric is given and leaves its choice to the practitioner. Since the construction requires points in $\mathbb{R}^n$, each task must be embedded as a vector. Therefore, I suspect that there is going to be an embedding step to transform each task in a benchmark into a shared metric space. The paper mentions some background literature on this part, so what I'll be doing is to follow the task embedding methods mentioned. The paper selects the Euclidean space in its theoretical descriptions for ease of explanation, which will most likely be the direction of this project to replicate
2. **Choice of $r$ and $\nu$.** The paper gives no guidance. When $r$ is much smaller than the pairwise distances, the balls are disjoint and $g_r$ is uniform; when $r$ is much larger, the balls nearly coincide and $g_r$ again approaches uniform. Informative weights therefore require $r$ on the scale of the pairwise distances. This may lead to some experiments with different values for $r$, $\nu$ and $\alpha$.
3. **Uniform sampling in a ball.** A point is drawn uniformly from $B_r(x) \subset \mathbb{R}^n$ as $x + r \, U^{1/n} \, g / \lVert g \rVert$, with $g \sim \mathcal{N}(0, I_n)$ and $U \sim \mathrm{Unif}(0,1)$.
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

**MMLU study.**

- *Data.* Per-task scores of the models on the MMLU leaderboard [3] are used instead of running models.
- *Weights.* Each of the 57 MMLU tasks is embedded as described in Section 2.2, and the task weights are computed with $f_\nu$.
- *Comparison.* Model rankings under the official uniform average are compared with rankings under the clone-robust weights.
- *Robustness test.* A noisy duplicate of one task is added to the benchmark, and the change in ranking under both aggregation rules is measured.

## 3.2. Running the code

The implementation is written in Python and depends only on NumPy, SciPy, pandas and Matplotlib, plus spaCy with its medium-size English word vectors for the text embedding of the tasks. Each experiment in Section 3.3 is a standalone script with fixed random seeds, so all reported numbers can be reproduced exactly. The MMLU scores and test questions are downloaded once from the public HELM release and cached with the code. On a 4-core CPU, the synthetic experiments take under a minute, and the MMLU experiments take about 25–40 minutes in total.

## 3.3. Results

### 3.3.1. Synthetic validation

The axioms and theorems were first tested on small point sets in $\mathbb{R}^2$, where the expected behaviour is known. All experiments use $r = 1$ and $k = 40{,}000$ samples per point, which gives a Monte Carlo standard error of about $0.003$; two weights are considered equal if they differ by less than $0.015$. All twelve checks pass (Table 1).

<p align="center"><em>Table 1: Synthetic checks of the axioms and theorems.</em></p>

| Property | Measured result |
|---|---|
| Axiom 1 (positivity) | Minimum weight $0.0209$ over 22 points, 20 of which are tight clones. |
| Axiom 2 (symmetry) | Equilateral triangle $(0.333, 0.334, 0.333)$; square $0.25$ each; two mirror pairs on a line $(0.272, 0.228, 0.228, 0.272)$. |
| Axiom 3 (clone fairness) | The weight gap between two points falls $0.037 \to 0.016 \to 0.004 \to 0.001$ as their distance falls $0.5 \to 0.2 \to 0.05 \to 0.01$. |
| Axiom 4 (continuity) | The largest weight change falls $0.049 \to 0.011 \to 0.006 \to 0.001$ as the perturbation falls $0.3 \to 0.1 \to 0.03 \to 0.01$. |
| Axiom 6 (locality) | Adding a perfect clone leaves the weights of points more than $2r$ away unchanged: $(0.193, 0.187, 0.190)$ before and after. |
| Clone-proofness, isolated point | With 0, 1, 3, 10 and 30 copies, the total weight of the class stays at $0.331$–$0.332$; under uniform weights it grows from $0.25$ to $0.91$. |
| Clone-proofness, point with a near neighbour | The class weight grows $0.215 \to 0.278$ with 30 clones, below the cap $\mathrm{vol}(B_r(x))/\mathrm{vol}(B_r(S)) = 0.282$; the distant points move $0.570 \to 0.569$. Uniform: $0.20 \to 0.89$. |
| Monte Carlo vs. exact (1-D) | Largest absolute error $0.0002$ with respect to the exact computation on intervals. |
| $f_\nu$ (Theorem 2), $\nu = \mathrm{Unif}[0, 2]$ | Triangle weights $(0.333, 0.334, 0.333)$; class weight of an isolated point with 0 vs. 10 clones: $0.324$ vs. $0.333$. |

<p align="center">
  <img src="results/sanity_axioms.png" alt="Synthetic sanity checks" /><br>
  <em>Figure 1: Left: weights as an extra point slides away from a point at the origin ($r = 1$), illustrating continuity and $2r$-locality. Right: total weight of a point and its clones when the point has one near neighbour.</em>
</p>

The case of a point with a near neighbour deserves a comment. There, the clones do gain some weight, because together they win a larger share of the overlap region with the neighbouring distinct point. This is consistent with the paper, which rejects the stronger class continuity (Axiom 5) and only requires locality (Axiom 6). The gain is bounded by the volume of the point's own ball, however many clones are added, and points further than $2r$ away are not affected (Figure 1, right).

### 3.3.2. Real benchmark: MMLU

**Setup.** The study uses MMLU rather than GLUE, because its 57 subjects contain clear families of near-duplicate tasks (e.g. the three high-school history subjects). Per-subject accuracies of 79 models are taken from the public HELM MMLU release (v1.13.0), together with the 14,042 test questions.

- *Text embedding (main).* Each subject is represented by a one-line description and 40 sampled test questions. This text is encoded with SIF-weighted pretrained word vectors, the component common to all subjects is removed, and the result is L2-normalised. The Euclidean distance between unit vectors, $\sqrt{2 - 2\cos}$, is monotone in the cosine distance, so the setting of Theorems 1–2 still applies. A fixed 8-dimensional PCA (80% of the variance) is fit once on the 57 original subjects and treated as part of the encoder, so that adding clones never moves existing tasks.
- *Score-based embedding (secondary).* Each subject is embedded from the models' standardised scores on it, so that the distance between two subjects is $\sqrt{1 - \rho}$ with $\rho$ their correlation across models, and reduced to 3 dimensions.
- *Weights.* $f_\nu$ with $\nu = \mathrm{Unif}[0, \alpha]$, estimated with Algorithm 3 using $M = 24$ radii and $k = 3{,}000$ samples per point and radius. For the text embedding, $\alpha = 1$ lies between the median nearest-neighbour distance ($0.38$) and the median pairwise distance ($1.31$); for the score-based embedding, $\alpha = 0.6$.
- *Evaluation.* Leaderboards are compared with Kendall's $\tau$.

Unless stated otherwise, the results below use the text embedding.

**Weights on the original suite.** The weights range from $0.0116$ to $0.0237$, compared with the uniform weight $1/57 = 0.0175$ (Figure 2). The highest weights go to human aging ($0.0237$), formal logic ($0.0234$), global facts ($0.0228$) and prehistory ($0.0222$). The lowest go to high-school European history ($0.0116$), high-school world history ($0.0119$), philosophy ($0.0119$), jurisprudence ($0.0125$), logical fallacies ($0.0128$), high-school US history ($0.0130$), college biology ($0.0138$) and high-school biology ($0.0141$), which are MMLU's own near-duplicate families. The nearest neighbours in the embedding are also sensible: high-school mathematics is closest to elementary mathematics and statistics, college physics to high-school physics and electrical engineering, and US history to world and European history.

<p align="center">
  <img src="results/mmlu_weights.png" width="500" alt="MMLU weights" /><br>
  <em>Figure 2: Clone-robust weights of the 57 MMLU subjects. The dashed line is the uniform weight 1/57.</em>
</p>

The leaderboard barely changes: $\tau = 0.995$ between uniform and clone-robust aggregation, the top 10 is identical, 69 of the 79 models keep their rank, and no model moves by more than two places. MMLU subjects are strongly correlated across models, so reweighting only reorders models whose scores were already very close. The score-based embedding gives more uneven weights (max/min ratio $7.0$ against $2.04$, with human sexuality alone at $0.073$) and changes the ranking more ($\tau = 0.954$; for example, DeepSeek v3 overtakes Claude 3.5 Sonnet (20241022) for first place).

**Clone injection.** To test robustness, $k$ clones of one subject are added to the benchmark, and the results are averaged over all 57 choices of the cloned subject. Two kinds of clones are considered:

- *exact clones,* with identical text and identical scores;
- *paraphrased clones,* with a reworded description, a different sample of the subject's questions, and scores resampled binomially with the subject's test size, as if from a fresh test split.

Table 2 reports Kendall's $\tau$ between the leaderboard on the augmented benchmark and the original leaderboard under the same aggregation rule. Table 3 reports the total weight captured by the cloned subject and its clones, which is initially $0.018$.

<p align="center"><em>Table 2: Leaderboard stability under cloning (mean Kendall's τ over the 57 subjects).</em></p>

| clones $k$ | uniform, exact | clone-robust, exact | uniform, paraphrase | clone-robust, paraphrase |
|---|---|---|---|---|
| 1 | 0.996 | 1.000 | 0.994 | 0.996 |
| 5 | 0.981 | 0.999 | 0.979 | 0.991 |
| 10 | 0.963 | 0.999 | 0.962 | 0.986 |
| 20 | 0.937 | 0.998 | 0.935 | 0.979 |
| 40 | 0.901 | 0.998 | 0.899 | 0.972 |

<p align="center"><em>Table 3: Total weight of the cloned subject and its clones (mean over the 57 subjects).</em></p>

| clones $k$ | uniform | clone-robust, exact | clone-robust, paraphrase |
|---|---|---|---|
| 5 | 0.097 | 0.023 | 0.054 |
| 10 | 0.164 | 0.024 | 0.075 |
| 20 | 0.273 | 0.025 | 0.103 |
| 40 | 0.423 | 0.026 | 0.139 |

Exact clones are neutralised almost completely. Paraphrased clones are only partly neutralised, but still gain about three times less weight than under the uniform average. In the worst case over subjects at $k = 40$, $\tau$ falls to $0.779$ under uniform weights, compared with $0.995$ (exact) and $0.899$ (paraphrase) under clone-robust weights.

**Adversarial cloning.** In a second test, for each model an adversary chooses the single subject whose 20 paraphrased clones improve that model's rank the most (Table 4, Figure 3).

<p align="center"><em>Table 4: Rank improvement available to an adversary who adds 20 paraphrased clones of one chosen subject.</em></p>

| | uniform | clone-robust |
|---|---|---|
| mean rank gained | 6.2 | 2.5 |
| median rank gained | 6 | 2 |
| largest gain | 15 places (Amazon Nova Lite, 34 → 19) | 8 places (Claude Instant 1.2) |
| models able to reach the top 5 (5 already there) | 11 | 7 |
| models able to reach first place | 4 | 3 |

The top four models are within about one percentage point of each other, so under either rule an adversary can reorder them.

<p align="center">
  <img src="results/mmlu_clones.png" alt="MMLU clone experiments" /><br>
  <em>Figure 3: Left: leaderboard stability as clones are added. Middle: weight captured by the cloned subject. Right: best rank each model can reach when the adversary chooses which subject to clone 20 times.</em>
</p>

**Sensitivity to the radius.** The experiment with 20 paraphrased clones was repeated for several values of $\alpha$ (Table 5). Class inflation is the weight of the cloned subject and its clones divided by the subject's original weight; under uniform weights it is $15.5\times$.

<p align="center"><em>Table 5: Effect of the radius scale α (20 paraphrased clones).</em></p>

| $\alpha$ | weight max/min | $\tau$ vs. uniform (original suite) | mean $\tau$ after 20 clones | class inflation (mean / max) |
|---|---|---|---|---|
| 0.25 | 1.16 | 0.999 | 0.956 | 11.2× / 14.9× |
| 0.5 | 1.43 | 0.998 | 0.970 | 8.0× / 12.4× |
| 1.0 | 2.04 | 0.995 | 0.979 | 6.0× / 9.9× |
| 2.0 | 2.08 | 0.996 | 0.980 | 5.8× / 9.0× |

Small radii treat paraphrases as distinct tasks and the weights approach uniform. The gains flatten beyond $\alpha \approx 1$, close to the median pairwise distance, as anticipated in Section 2.2.

**Effect of embedding quality.** Since paraphrased clones are only partly neutralised, the quality of the embedding was varied by changing the number of sample questions per subject, with everything else fixed. 20 paraphrased clones are added to each of 19 subjects (every third subject), with $\alpha = 1$. Tightness is the median distance from a subject to its paraphrases divided by its distance to the nearest different subject (Table 6).

<p align="center"><em>Table 6: Effect of embedding quality (20 paraphrased clones, α = 1).</em></p>

| questions per subject | tightness | class inflation | mean $\tau$ |
|---|---|---|---|
| 5 | 1.12 | 9.7× | 0.959 |
| 15 | 0.81 | 7.8× | 0.969 |
| 40 | 0.49 | 5.9× | 0.978 |
| 100 | 0.21 | 3.5× | 0.989 |
| uniform weights | – | 15.5× | – |

Protection improves steadily as tightness decreases: the closer the embedding places paraphrases relative to genuinely different tasks, the more weight they share.

**Accuracy guarantees.** The sample sizes above were chosen empirically and are far below the bounds of Theorems 3 and 4. For $|S| = 57$, $\varepsilon = 0.01$ and $\delta = 0.05$, Theorem 4 requires $M \ge 6.7 \times 10^5$ radii and $k \ge 1.4 \times 10^9$ samples per point and radius, compared with $M = 24$ and $k = 3{,}000$ used here. The bounds are worst-case, since they control all $|S|$ weights simultaneously through a union bound; in practice, the one-dimensional comparison in Section 3.3.1 shows errors of $2 \times 10^{-4}$ with far fewer samples.

# 4. Conclusion

TODO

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
17. D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt. Measuring Massive Multitask Language Understanding. In *Proc. ICLR 2021*. https://doi.org/10.48550/arXiv.2009.03300
18. P. Liang et al. Holistic Evaluation of Language Models. *Transactions on Machine Learning Research*, 2023. https://doi.org/10.48550/arXiv.2211.09110

# Contact

Burak Hocaoğlu - burak.hocaoglu@metu.edu.tr
