# Experiment 17 · Can two hidden ReLU layers be recovered from external observations?

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_16.md) · [Next](EXPERIMENT_18.md)

**Yes, for this trained network.** We recovered both layers of 32 units, including all 1,024 connections between them, up to permutation and positive scaling. We used 7,309 exact vector queries, covering 7,222 distinct inputs. The recovered arithmetic ring computes the teacher’s real function for every input. An independent extraction from ordinary FP64 observations gave **2.20 × 10⁻⁷** relative error on 4,096 new inputs.

[Explore the inferred gate patterns](../results/relu_17/index.html) · [Results and diagnostics](../results/relu_17/evaluation.json) · [Exact observations](../results/relu_17/exact/observations.json.gz) · [FP64 observations](../results/relu_17/float64/observations.json.gz) · [Exact ring](../results/relu_17/exact/exact_ring.json) · [Oscillator program](../results/relu_17/exact/oscillator.npz) · [Reproduce](#reproduce)

The extractor knew the architecture, dimensions and activation. It could choose inputs and observe each complete output vector. It received no teacher weights, hidden states, training labels or derivatives. The [private audit](../src/evaluate_deep_relu.py) read the teacher after extraction to check the recovered function. A [separate rebuild](../src/verify_deep_relu.py) in a fresh directory with only compiler code and recorded input–output pairs reproduced all three programs.

## What changed when we added the second layer?

We trained three dense, bias-free, square matrices of width 32. In column-vector notation,

$$
f(x)=C\,\mathrm{ReLU}\!\left(B\,\mathrm{ReLU}(Ax)\right).
$$

For [one ReLU layer](EXPERIMENT_16.md), the difference $f(x)-f(-x)$ was a linear map. With two layers this shortcut failed. Applying the odd difference to the basis and extending it linearly gave **28.54% relative error** against the actual odd difference on fresh inputs. A direct linear least-squares fit to the complete function gave **83.03%** error.

Instead we used a property of the local input–output maps. Where the positive/negative signs are fixed, the teacher is linear with matrix

$$
J(x)=C D_2(x) B D_1(x) A,
$$

where each diagonal entry of $D_1$ or $D_2$ is 1 for an active ReLU and 0 otherwise. We can infer these local responses by querying nearby inputs. No gradient API is required.

## Step 1 · Find recurring first-layer directions

[Scan implementation](../src/deep_relu_scan.py) · [Scan record](../results/relu_17/exact/scan.json)

Near an isolated switch the difference between the maps on the two sides is rank one. Up to the sign of the crossing, a first-layer switch gives

$$
\Delta J=(C D_2 B_{:i})A_{i:}.
$$

The row $A_{i:}$ stays the same as the surrounding second-layer state changes. A second-layer switch gives

$$
\Delta J=C_{:j}(B_{j:} D_1 A).
$$

Here the output column stays fixed and the input direction can change. This distinction lets us search for first-layer units by looking for **the same input direction with different output directions** on separate paths.

Each path consists of the line segments $u\to v$ and $v\to -u$. We bisect intervals with a nonzero midpoint difference through depth nine. We compare small input shifts at both ends using five shared directions. For a single rank-one jump, these differences all point along the bend’s output direction. Their relative sizes give five projections of the input normal, up to scale. This screen saves us from measuring every coordinate at every bend.

| Path | Bent intervals | Passed directional check | First-layer directions seen repeatedly so far |
|---|---:|---:|---:|
| 1 | 45 | 43 | 0 |
| 2 | 42 | 42 | 28 |
| 3 | 47 | 46 | 32 |

The screen is a candidate search. Multiple nearby crossings can be missed, and matching a few projections is insufficient to prove identity. We measure the full 32-coordinate jump for one strong witness per candidate. We then test opposite inputs approximating the inverse images of the signed coordinate axes. With an invertible first map, an isolated negative first coordinate gives zero. The opposite sign gives a visible response provided its column of $B$ has a positive entry and the output map does not annihilate it. These tests orient the recovered rows.

The three scans required 2,597 calls. Full-coordinate differences took 2,048 and orientation tests another 64. That gives **4,709 calls** through first-layer recovery.

## Step 2 · Keep the first layer active

[Identification implementation](../src/deep_relu_identify.py)

We choose 40 inputs, called anchors, using the approximate inverse of the recovered first map. Their intended first preactivations are positive. Thirty-two emphasize one coordinate with a small positive background. Eight use dense positive vectors. Inputs are rounded to the public $2^{-30}$ grid.

For each anchor, one center query and 64 positive/negative coordinate shifts determine a candidate local matrix. The two sides of each finite difference must agree about the midpoint. The initial step $2^{-14}$ worked on all 40 anchors, requiring **2,600 more calls**. The private audit later verified that every first-layer gate was active at every anchor.

Within these regions let $R=BA$ and $D_k$ denote the unknown second-layer gate pattern. Then

$$
J_k=C D_k R,\quad S=\sum_k J_k=C N R,\quad N=\sum_k D_k.
$$

Provided $S$ is invertible, the transformed matrices satisfy

$$
\boxed{S^{-1}J_k=R^{-1}N^{-1}D_k R.}
$$

This is the key simplification. All these observed matrices share an eigenbasis. For a particular unit $j$ their eigenvalues are either zero or $1/n_j$, where $n_j$ counts how many anchors activate it. The binary activity patterns can therefore be read from a common diagonalization.

We diagonalize eight random linear combinations, retain the one with the smallest discrepancy from the predicted diagonal form and recover the binary patterns. Even for the exact run this discovery step is numerical. We check the resulting discrete hypotheses in exact arithmetic.

- The 40 × 32 gate matrix had rank 32 and 32 distinct columns.
- There were 776 active entries out of 1,280, or 60.6%.
- The least frequent unit was active at five anchors. The most frequent was active at 34.
- In the independent audit **all 1,280 inferred second-layer gate states matched** after aligning the recovered units.

## Step 3 · Recover the middle and output matrices

Let $M_{kj}=(D_k)_{jj}$. For a fixed probe direction $p$,

$$
J_k p=\sum_j M_{kj}\,C_{:j}(R_{j:}p).
$$

Select 32 independent rows of $M$ and solve these equations. Each resulting vector is an output column times a scalar. We use $p=(1,2,\ldots,32)^\top$ and require all relevant scalar projections to be nonzero. After normalizing these directions we use $S$ and the activation counts to recover the rows of $R$ in the new coordinates. Active anchors determine their signs. Finally solve $\widehat B\widehat A=\widehat R$.

For exact observations the solves use integer elimination and rational back substitution. The recovered factors reproduced all 40 measured local maps exactly. Agreement on those regions is useful evidence but does not by itself prove global equivalence.

## The all-input certificate

For each recovered first-layer row we found its unique original row and a positive scale $\alpha_i$. For each recovered output column we found a unique original column and a positive scale $\beta_j$. The [audit](../src/evaluate_deep_relu.py) then checked the middle weights individually.

$$
\widehat A_{i:}=\alpha_i A_{\pi(i):},
\qquad \widehat C_{:j}=\beta_j C_{:\tau(j)},
\qquad \alpha_i\beta_j\widehat B_{ji}=B_{\tau(j),\pi(i)}.
$$

All 32 first-layer rows, 32 output columns and 1,024 middle coefficients satisfied these identities exactly. Since $\mathrm{ReLU}(s x)=s\,\mathrm{ReLU}(x)$ for $s>0$, the first scale cancels in the middle layer. The second layer’s preactivation is then the corresponding teacher value divided by $\beta_j$. The output column cancels that remaining factor. Summing over the reordered units proves equality for **all real inputs**, including the boundaries.

This proof uses private weights only for verification. The program itself is inferred entirely from external observations. We do not claim that a finite transcript proves uniqueness among all possible neural networks.

## Local execution and accuracy

[Runtime code](../src/deep_relu_lattice.py) · [Exact scan](../results/relu_17/exact/scan.json) · [FP64 scan](../results/relu_17/float64/scan.json) · [Fixed-point scan](../results/relu_17/fixed/scan.json)

**Arithmetic ring.** Each site holds three local sequences of integer coefficients with a positive common denominator per stage. On tick $t$ of a stage, site $i$ receives coordinate $(i-t)\bmod 32$, multiplies it by the corresponding row coefficient and accumulates the result. After 32 ticks the complete row sum is at its own site. The first two stage boundaries clamp negative sums to zero. The third returns the signed output. The result is a 96-tick local arithmetic program. Integer representation avoids numerical rounding.

The reloaded exact ring had **zero mismatches across 4,128 scalar checks**. Inputs included 64 signed integer vectors, 32 points exactly on first-layer boundaries, 32 points exactly on second-layer boundaries with all first units positive, and the origin. These checks test the executor independently of the parameter certificate.

**Oscillator chain.** Each recovered linear map uses the 123-tick construction from [Experiment 15](EXPERIMENT_15.md). There are three consecutive rotation meshes and two local rectification steps applied at the internal boundaries, for 369 ticks total. The ReLU operation is supplied explicitly. Both the original teacher and packed oscillator store 3,072 scalars. The oscillator file occupies 25,320 bytes. The exact ring file is 858,494 bytes because its rational coefficients require large integers. This construction demonstrates local execution without parameter savings.

The table reports relative Frobenius error over 4,096 fresh Gaussian vectors. The two execution columns change the arithmetic of the oscillator program. The exact arithmetic ring is a separate implementation.

| Source of observations | Queries | FP64 execution | FP32 execution | Largest absolute error, FP64 |
|---|---:|---:|---:|---:|
| Exact learned map | 7,309 | 3.631e-15 | 8.799e-7 | 1.221e-14 |
| Ordinary FP64 | 7,309 | 2.198e-7 | 8.955e-7 | 9.402e-7 |
| Fixed-point control¹ | 8,178 | 3.335e-15 | 8.247e-7 | 9.548e-15 |

¹ The fixed-point control uses a different teacher with weights rounded to multiples of $1/32$. Its ordinary FP64 evaluations were exact for all 8,178 chosen inputs, as independently checked against the rational map. It also passed the full factor certificate and 4,128 scalar tests. Against the original unrounded teacher the modified program has **12.66%** relative error.

For the main exact run the oracle evaluates the real map of the stored binary64 weights with integer numerators and a shared power-of-two denominator. This high-precision interface is a stronger assumption than normal inference. For the ordinary FP64 run the entire teacher uses floating-point arithmetic. Its oscillator error of 2.198e-7 is small and nonzero. We make no exactness claim for that run.

### Do both gates matter?

Using the oscillator compiled from exact observations, we disabled each local rectifier while keeping the fitted coefficients fixed. Errors are relative to the trained teacher.

| Active operations | Relative error on fresh inputs |
|---|---:|
| Both rectifiers | 3.631e-15 |
| Second only | 88.50% |
| First only | 129.82% |
| Neither | 146.13% |

These interventions measure sensitivity of this specific program. They do not measure the best possible alternative with fewer gates.

## Scope and limitations

- We used active, unrestricted vector queries. This protocol requires the ability to select inputs near a bend and to query opposite directions. A single passive trajectory does not supply these measurements in general.
- We assumed square, invertible maps, no biases, visible first-layer switches and a full-rank set of second-layer gate patterns. A dead unit, coincident boundaries, unseen activation patterns, ill-conditioned solves or a zero probe projection can break recovery. Additional nonlinear layers change the simultaneous diagonalization argument.
- This is one trained synthetic network and a rounded control. Condition numbers for the learned matrices were about 1.92, 46.5 and 7,827. The procedure is a candidate recovery method with a successful exact certificate for these two instances. There is no universal query bound.
- The [teacher](../src/deep_relu_teacher.py) trained on 4,096 examples of a separate random two-ReLU function for 1,800 full-batch Adam updates. Its relative error against that synthetic task was **25.25%** on the fresh batch. The lattice reproduced the fitted teacher, including those mistakes. Training used seed 17001, scans 17002, anchors 17003, diagonalization 17004 and fresh evaluation 17005. See the [training history](../results/relu_17/training.json).
- Compared with the one-layer experiment’s 633 queries, this run required about 11.55 times as many calls. The protocols, trained functions and conditioning differ. Two measurements do not establish a scaling law.

## Reproduce

From the study directory, use the local Python and NumPy environment. All calculations run on CPU. To rebuild solely from the saved transcripts, use the following commands. The verifier compares scan records and exact programs, and requires identical oscillator arrays in the same numerical environment.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_deep_relu.py
~~~

To retrain, capture observations, identify each program in a separate process, and rerun the independent checks and viewer, use the following commands. They regenerate the local artifacts.

~~~powershell
& $py -B src/deep_relu_teacher.py
foreach ($mode in 'exact','float64','fixed') {
    $dir = "results/relu_17/$mode"
    & $py -B src/observe_deep_relu.py $mode
    & $py -B src/deep_relu_identify.py "$dir/observations.json.gz" $dir
}
& $py -B src/evaluate_deep_relu.py
& $py -B src/view_deep_relu.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

To execute both programs without loading any teacher, use the following.

~~~python
from pathlib import Path
import numpy as np
from deep_relu_lattice import ExactProgram, run
from linear_lattice import Program

folder = Path("results/relu_17/exact")
x = np.arange(32) - 16
ring = ExactProgram.load(folder / "exact_ring.json")
oscillator = Program.load(folder / "oscillator.npz")
reference = np.array(ring.run(x), dtype=float)
np.testing.assert_allclose(run(oscillator, x), reference, atol=1e-12, rtol=1e-12)
~~~
