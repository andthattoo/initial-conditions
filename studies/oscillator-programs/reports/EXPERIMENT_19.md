# Experiment 19 · Adaptive probes resolve both incomplete extractions

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_18.md) · [Next](EXPERIMENT_20.md)

**Both remaining teachers now have exactly equivalent 32-site lattice programs.** The most informative control came from stopping a little early. Each incomplete lattice agreed exactly with its teacher on all 4,096 random inputs. The next targeted inputs exposed a mistake in every selected region.

[Explore both runs](../results/relu_19/index.html) · [Teacher 18102 audit](../results/relu_19/18102/metrics.json) · [Teacher 18103 audit](../results/relu_19/18103/metrics.json) · [Previous attempts](../results/relu_18/extended.json)

## The result

| Measurement | Seed 18102 | Seed 18103 |
|---|---:|---:|
| Previous extended scan, queries | 60,881 | 113,013 |
| Previous outcome | 15 entries unresolved | 31 of 32 output directions |
| New exact queries | 28,107 | 28,967 |
| Distinct inputs | 27,890 | 28,651 |
| Output directions | 32 of 32 | 32 of 32 |
| Third-map weights directly exposed | 1,022 of 1,024 | 1,017 of 1,024 |
| Unseen weights safely set to zero | 2 | 7 |
| Selected locally linear regions | 131 | 121 |
| Exact scalar mismatches | 0 of 5,152 | 0 of 5,152 |
| Rational ring, all real inputs | Proved | Proved |

[Experiment 18](EXPERIMENT_18.md) retained summaries for the replication teachers. We recreated them with its unchanged training code and seeds 18102 and 18103, saving the [new checkpoints](../results/relu_19) separately. Each teacher is a bias-free network of width 32 with three hidden ReLU layers,

$$
f(x)=D\,\rho(C\,\rho(B\,\rho(Ax))), \qquad \rho(t)=\max(t,0).
$$

We supplied the architecture, width and exact vector-valued input–output interface. The probe policy chose inputs on a $2^{-30}$ grid. Each response gives the exact real output of the stored binary64 coefficients as integers with a shared denominator. No hidden states, gradients, masks or teacher matrices were passed to the extractor. There was no separate lattice training.

The [collector](../src/observe_adaptive.py) and [extractor](../src/adaptive_identify.py) run in separate processes. The [isolated replay](../src/verify_adaptive.py) reconstructed the two rings, scan logs and floating-point oscillator arrays from compiler code and saved observations in a temporary directory. The private checkpoints are needed for the independent proof. Query counts include repeated inputs, finite differences and failed proposals in each final capture. They exclude exploratory runs, offline replay, auditing and the previous experiment. We developed the procedure on these two known failures. This is a targeted recovery result and gives no general success rate.

## 1. Find a direction the current program cannot explain

As in Experiment 18, recurring changes of slope recover the first map $\hat A$ and effective second map $\hat G$ in the region $\hat A x>0$. Recovered coordinates may permute units and rescale them positively. Set $\hat B=\hat G\hat A^{-1}$. In this region the second gate signs come from $\hat G x$.

The old procedure required a repeated output direction across different paths. Here a single interval can supply a candidate when both endpoints have identical second-gate signs, the projected slope jump is rank one, and the midpoint gap is independent of the existing directions. The first two layers stay linear on this entire segment. If exactly one third gate changes, the gap

$$
f(l)+f(r)-2f((l+r)/2)
$$

is a positive multiple of that gate's output column. The sign follows from the convexity of a scalar ReLU. The numerical tests are filters for promising candidates. The final exact audit is what rules out incorrect matches.

For the output directions collected so far, let $Q$ have orthonormal columns spanning their range. The [adaptive search](../src/adaptive_discover.py) assigns each new input the score

$$
r(x)=\frac{\lVert f(x)-QQ^\mathsf{T} f(x)\rVert_2}{\lVert f(x)\rVert_2},
\qquad r(x)=0\text{ if }f(x)=0.
$$

High scores reveal activity outside the current span. We prioritize the largest residual, alternate destinations between a low-residual point and a generic interior point, and refine bends on the chord. After a discovery we recompute the remaining candidates' scores. At most five chords are refined in a batch.

Where should the endpoints come from? First aim for individual second-layer axes. Then vary a positive cost vector $p$ and solve a linear program for each source $j$,

$$
\min_{h,z}\ p^\mathsf{T}z+0.002\,\mathbf{1}^\mathsf{T}h
\quad\text{subject to}\quad
h\ge0,\quad z\ge0,\quad z\ge\hat B h,\quad \hat B_{j:}h\ge1.
$$

The solution rewards a particular source while suppressing competing positive coordinates. Normalize $h$, add a small positive offset, and query near $x=\hat A^{-1}h$. This uses the already observed geometry to generate physically reachable inputs.

| Search stage | 18102 | 18103 |
|---|---:|---:|
| Queries through first two maps | 12,786 | 12,604 |
| Output directions already visible | 23 | 17 |
| After initial axis probes | 30 | 21 |
| Additional chords refined, including axis stage | 7 | 15 |
| Queries through all 32 output directions | 14,625 | 17,233 |

Seed 18103 is the instructive case. After 31 directions, **ten consecutive candidate batches** had peak residuals below $10^{-15}$. A later batch reached $0.00645$. One additional chord isolated the missing direction. A vanishing residual on a sample is weak evidence of complete recovery.

## 2. Open a particular pair of gates

In a region where the first layer is open, let $J$ be the local linear map measured by external differences. Let $M_2,M_3$ be diagonal matrices of open gates. Then

$$
\hat D^{-1} J\hat G^{-1}=M_3\hat C M_2.
$$

The sign of $\hat G x$ identifies source activity. Positive coordinates of $\hat D^{-1} f(x)$ identify receiving activity. A coefficient becomes directly measurable when both gates open. The scan chooses regions greedily by the number of new coefficients they expose. It measures symmetric differences at decreasing step sizes until it detects no bend. Each accepted coefficient is then solved over exact rationals from the recorded observations.

The initial axis probes and two rounds of projected search still left 16 and 19 holes. The new step targets the boundary of each missing source. For missing entry $(i,j)$, use the known part of row $i$ to estimate a score vector $w$. Set $w_j=0$ and penalize other unmeasured entries. At several small positive levels $\ell$, solve

$$
\max_{h}\ w^\mathsf{T}\rho(\hat B h)
\quad\text{subject to}\quad
\mathbf{1}^\mathsf{T}h=1,\quad h_k\ge 2\times10^{-6},\quad \hat B_{j:}h=\ell.
$$

This places the source just inside its active region, where even a strongly negative connection contributes only a small amount. The other known terms try to keep the receiver open. This also explains why driving the source harder can be counterproductive.

The [mixed-integer solver](../src/adaptive_identify.py) uses binary variables only for rewarded positive terms. For $w_k\le0$, the inequalities $z_k\ge0$ and $z_k\ge\hat B_{k:}h$ suffice for the objective. For $w_k>0$, add $z_k\le U_k t_k$ and $z_k\le\hat B_{k:}h-L_k(1-t_k)$ with binary $t_k$. The row minimum $L_k$ and maximum $U_k$ bound the preactivation on the simplex. A small seeded offset moves probes away from other exact gate boundaries. The solver proposes inputs. Only the teacher response can establish exposure.

| Cumulative state | 18102 exposed | 18103 exposed |
|---|---:|---:|
| Initial patches | 902 | 936 |
| First projected search | 1,003 | 998 |
| Additional starts | 1,008 | 1,005 |
| First mixed-integer round | 1,022 | 1,017 |
| Two more rounds | 1,022 | 1,017 |

The last successful round needed just 32 and 38 candidate inputs, respectively, in addition to the local stencil queries. The [18102 scan](../results/relu_19/18102/scan.json) and [18103 scan](../results/relu_19/18103/scan.json) contain the selected points, activity masks, query budgets and discovery history.

## 3. What the last probes actually fixed

The [early-stopping control](../src/adaptive_ablation.py) reconstructs the rational program immediately before the mixed-integer searches. It keeps all entries already measured and fills the remaining positions with zero. It applies the same zero-fill convention as the final programs. It compares exact output vectors to the certified final ring on the same fresh Gaussian inputs used for oscillator benchmarking, plus the later selected region anchors.

| Early program | Random inputs with an error | Targeted inputs with an error | Peak absolute error on targeted inputs |
|---|---:|---:|---:|
| [18102](../results/relu_19/18102/ablation.json) | 0 / 4,096 | 14 / 14 | $4.58\times10^{-4}$ |
| [18103](../results/relu_19/18103/ablation.json) | 0 / 4,096 | 12 / 12 | $6.27\times10^{-4}$ |

These 26 probes are deliberately selected counterexamples. They establish the existence of missed behavior and do not estimate how frequent it is under a natural input distribution. The same 4,096 random inputs were shared by the two teachers. Each incomplete ring would have passed that entire random test.

## 4. Why the remaining nine weights can be zero

Some missing coefficients share a receiver. We need to prove that setting them to zero **together** preserves its output. All unobserved values were filled with zero by the extractor. The [audit](../src/evaluate_adaptive.py) uses the teacher only after export, matches all three sets of hidden directions by positive scaling and permutation, verifies every exposed weight as a rational identity and groups unobserved entries by row.

Write $w$ for an original row of $C$, $w'$ for its zero-filled version in the same coordinates, and $b_k$ for a row of $B$. For $h\ge0$, let $z=\rho(Bh)$. When all changed sources are closed, $wz=w'z$. For each changed source $j$, the [proof procedure](../src/adaptive_bound.py) verifies both rows are inactive on the cone $b_j h\ge0$. If one row dominates the other componentwise, bounding the larger row suffices since $z\ge0$.

For a row $v$ requiring verification, split its other entries into positive indices $P$ and negative indices $N$. The contribution of the source on this cone is exactly $v_j b_j h$, including when $v_j<0$. The other positive terms sum to the maximum over subsets of $P$. For every subset $S\subseteq P$ find nonnegative $\mu$ and $0\le\theta_k\le1$ satisfying

$$
v_j b_j+\sum_{k\in S}v_k b_k+
\sum_{k\in N}\theta_k v_k b_k+\mu b_j\ \le\ 0
$$

componentwise. This is an upper bound because $v_k\rho(b_kh)\le\theta_k v_k b_k h$ for negative $v_k$ and $\mu b_j h\ge0$. Dotting with $h\ge0$ proves the output gate is closed. Every numerical witness is rechecked with exact integer or rational arithmetic.

| Seed | Rows with replacements | Entries replaced | Componentwise inequalities |
|---|---:|---:|---:|
| 18102 | 1 | 2 | 32,768 |
| 18103 | 5 | 7 | 115,712 |

The verifier checks both endpoints of the proposed substitution where necessary. It proves equality of the whole gated row. It does not claim that every possible assignment to the missing entries is equivalent. The new and old parameter vectors are distinct yet realize the same function. Their individual values cannot be uniquely identified from external responses alone.

Combining these certificates with the exact factor checks proves equality of the full functions by positive homogeneity and permutation symmetry of ReLU. The guarantee depends on the known model class and a separate check of the private weights. The software runs rational inputs exactly. The algebra establishes identity on all real inputs.

## 5. Execution and checks

Each [local program](../src/recursive_relu_lattice.py) has 32 sites, four stages and three ReLU boundaries. The exact ring shifts signals one neighbor per tick, accumulating the corresponding products at each site. A full input takes 128 ticks. The alternative oscillator uses adjacent rotations and signed gains, stores 4,096 scalar coefficients and takes 492 ticks. The teacher also has 4,096 weights. There is no demonstrated parameter compression or speedup.

| Check | 18102 | 18103 |
|---|---:|---:|
| Inferred gate decisions checked | 8,384 | 7,744 |
| Exact response vectors rechecked | 28,107 | 28,967 |
| Exact examples, 64 random integers, zero and 96 switch boundaries | 161 | 161 |
| FP64 oscillator relative error | $3.37\times10^{-15}$ | $4.06\times10^{-15}$ |
| FP32 oscillator relative error | $9.37\times10^{-7}$ | $1.04\times10^{-6}$ |
| Least-squares linear fit relative error | 0.894 | 0.885 |

Numerical errors use the Frobenius norm of the difference divided by the teacher output norm across 4,096 fresh Gaussian vectors. Both oscillators were compiled from **exact observations**. The FP64 and FP32 labels describe execution precision. The exact result is limited to the rational rings. We have not tested whether rounded observations suffice for these two difficult teachers.

## Reproduce the results

Use Python 3.12, NumPy 2.3.5 and SciPy 1.16.3. To verify the saved observations and both programs from the study directory, run the following.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_adaptive.py
& $py -B src/evaluate_adaptive.py
& $py -B src/adaptive_ablation.py
& $py -B src/view_adaptive.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

To regenerate the teachers, queries and programs before running those checks, use the commands below. The adaptive paths depend on numerical decisions by the linear algebra and optimization libraries. Replay fails explicitly if the proposed inputs differ from the transcript.

~~~powershell
& $py -B src/adaptive_teacher.py
foreach ($seed in 18102,18103) {
    & $py -B src/observe_adaptive.py $seed
    & $py -B src/adaptive_identify.py "results/relu_19/$seed"
}
~~~

To run both standalone lattices without a teacher, use the following.

~~~python
from pathlib import Path
import numpy as np
from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, run

for seed in (18102, 18103):
    folder = Path("results/relu_19") / str(seed)
    ring = ExactProgram.load(folder / "exact_ring.json")
    mesh = Program.load(folder / "oscillator.npz")
    x = np.arange(32) - 16
    y = np.asarray(ring.run(x), dtype=float)
    np.testing.assert_allclose(run(mesh, x), y, rtol=1e-12, atol=1e-12)
~~~
