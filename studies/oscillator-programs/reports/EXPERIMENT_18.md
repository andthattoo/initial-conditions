# Experiment 18 · Recovering three nonlinear layers from external observations

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_17.md) · [Next](EXPERIMENT_19.md)

**The extracted 32-site ring computes exactly the same function as the trained three-ReLU network on every real input.** One learned weight was impossible to determine, even with unlimited exact queries. Omitting it left the function unchanged. The proof below shows why.

[Explore the 1,024 connections](../results/relu_18/index.html) · [Measurements](../results/relu_18/metrics.json) · [Exact program](../results/relu_18/exact/exact_ring.json) · [Replication results](../results/relu_18/replications.json)

## What was observed

We used a width-32, bias-free teacher with real input and output vectors and four square matrices,

$$
f(x)=D\,\rho(C\,\rho(B\,\rho(Ax))),\qquad \rho(t)=\max(0,t).
$$

The architecture, activation, width, and numerical units were known. The extractor chose **adaptive inputs** and saw only the 32 outputs per query. All slope measurements below use differences of external responses. No gradients, activations, teacher matrices, or hidden masks appear in the transcripts. This tests active system identification. A passive sequence of ordinary inputs offers no such guarantee of visiting the needed regions.

The [training script](../src/recursive_relu_teacher.py) drew a synthetic target and a separate initial teacher from independent orthogonal matrices using seed 18001. It fitted the teacher on 4,096 Gaussian examples for 1,800 full-batch Adam updates. Relative error against the synthetic target was 0.2604 on the training set and 0.2671 on fresh data. **Our reference for extraction is the fitted teacher.** The lattice received no separate training.

The exact oracle evaluates the real map defined by the stored binary64 coefficients using integers and powers of two. Each response is an integer vector with a common denominator. The ordinary oracle performs binary64 arithmetic and returns rounded outputs. Both take inputs on a $2^{-30}$ grid. Each capture used 29,496 queries, about 4.04 times the 7,309 used in [Experiment 17](EXPERIMENT_17.md). The exact transcript contains 28,976 distinct inputs.

We inspected the main teacher during method development to diagnose rarely switching units. The final [collector](../src/observe_recursive_relu.py) gives the scan a callable input–output interface. A [clean replay](../src/verify_recursive_relu.py) rebuilt the exact program, both oscillators and their scan records from each transcript in a temporary directory without the teacher checkpoint or teacher code. The all-input proof separately uses private weights. We also ran the procedure on three other trained teachers to check how well this approach transfers.

## How the recursion works

### 1. Find the first set of switching planes

Write $M_k$ for a diagonal matrix of zero or one gates at layer $k$. Within an open region of fixed gates the linear response is

$$
J=D M_3 C M_2 B M_1 A.
$$

Crossing a single first-layer switch changes this matrix by the outer product

$$
\Delta J=\pm (D M_3 C M_2 B_{:i})\,A_{i:}.
$$

The right factor is fixed as downstream gates change. The left factor can change. We reuse the [two-layer scan](../src/deep_relu_scan.py) to bisect bent intervals on chords, reject mixed slope changes, and group repeated input directions with different output directions. Five shared probe directions screen each candidate before a full coordinate stencil. For a single switch, the midpoint gap $f(l)+f(r)-2f((l+r)/2)$ is a positive multiple of its output factor. Scanning four input paths recovered 32 first-layer directions. Probing both signs of their inverse basis selected the active side. The first stage cost 6,640 queries.

### 2. Repeat the same measurement one layer deeper

Use the recovered first matrix $\hat A$ to choose $x=\hat A^{-1}h$ with $h>0$. Check the rounded endpoints are inside the region. All first gates remain open along each chord. The function there has **two** hidden nonlinearities with effective first map $G=BA$. In these coordinates the remaining single-switch changes are

$$
\begin{aligned}
\Delta J_2 &= \pm(D M_3 C_{:j})\,G_{j:},\\
\Delta J_3 &= \pm D_{:i}\,(C_{i:} M_2 G).
\end{aligned}
$$

Now the same recurring right-factor test finds the rows of $G$. Recurring oriented output directions with changing right factors identify columns of $D$. To orient a row of $G$, compare the corresponding column of $J\hat G^{-1}$ on both sides. It vanishes on the closed side. The estimated second map is $\hat B=\hat G\hat A^{-1}$.

Ten interior chords found all 32 second-layer directions but only eight output directions. Reordering the same easy inputs can leave rare switches hidden. We used the recovered $\hat B$ to design more informative inputs. For each second-layer unit $j$, the [scan](../src/recursive_relu_scan.py) approximately minimizes

$$
\frac12(\hat B_{j:}h-1)^2+
\frac12\sum_{k\ne j}\rho(\hat B_{k:}h)^2,\quad h\ge0.
$$

These projected iterations choose **queries**. A small positive offset keeps the first layer open. The next 20 chords between these probes brought the output count to 32 at query 20,290. We never needed a region with every second-layer gate open.

### 3. Read one block of the third map at a time

Knowing $\hat G$ and $\hat D$ gives an especially useful identity in the all-positive first region,

$$
K=\hat D^{-1}J\hat G^{-1}=M_3\hat C M_2.
$$

The signs of $\hat G x$ give the second gates. The positive coordinates of $\hat D^{-1}f(x)$ give the third gates. Consequently, $K_{ij}$ is the actual coefficient in the recovered coordinates whenever both gates are active. A zero under a closed gate tells us nothing about the coefficient.

The [extractor](../src/recursive_relu_identify.py) starts with existing switch endpoints and approximate axis pulses. It uses the partial third map to search for inputs that activate each missing pair. A projected search rewards the target third preactivation, discourages other unknown terms and pushes the requested second gate open. Only an observed response earns coverage. A greedy selection within each round chooses the regions that reveal the most new weights. Symmetric coordinate probes reduce their step if they detect a bend.

| Cumulative stage | Selected regions | Coefficients exposed | Queries |
|---|---:|---:|---:|
| Initial patches and axis pulses | 25 | 889 | 22,114 |
| First targeted round | 98 | 1,022 | 29,402 |
| Additional starting points | 99 | 1,023 | 29,482 |
| Two further rounds | 99 | 1,023 | 29,496 |

Of the 1,023 exposed weights, 127 occurred in just one selected region. The [exact scan](../results/relu_18/exact/scan.json) records every selected input and gate pair. The audit verified all 6,336 inferred second and third gate decisions. Directions, masks and query choices use numerical heuristics even in the exact run. After selection the extractor solves the linear equations over rationals and fills the last unseen entry with zero. Finite coverage alone cannot justify that choice.

## Why the missing weight is genuinely invisible

The extractor left recovered entry $(32,27)$ at zero. Using one-based indices throughout this section, the independent audit matched it to **teacher $C_{2,19}=0.014828225172537794$**. Its source is second-layer unit 19 and its destination is third-layer unit 2.

Let $h=\rho(Ax)\ge0$, let $b_k$ be row $k$ of $B$, let $w$ be the affected row of $C$, and write $j=19$. The value of interest is

$$
q(h)=\rho\left(\sum_k w_k\rho(b_k h)\right).
$$

If $b_j h\le0$, the source contributes zero. It suffices to show that when $b_j h\ge0$, the destination is off for both the original and zeroed coefficients.

Let $P$ and $N$ be the positive and negative entries of $w$ excluding $j$. For any $0\le\theta_k\le1$ and negative $w_k$ we have $w_k\rho(b_k h)\le\theta_k w_k b_k h$. The positive terms sum to the maximum over subsets $S\subseteq P$ of $\sum_{k\in S}w_k b_k h$. On the specified half-space we may also add $\mu b_j h\ge0$ to an upper bound. Thus it suffices to find, for every subset $S$, multipliers satisfying the **componentwise** inequalities

$$
\sum_{k\in S}w_k b_k+\max(w_j,0)b_j+
\sum_{k\in N}\theta_{S,k}w_k b_k+\mu_S b_j\ \le\ 0,
\quad 0\le\theta_{S,k}\le1,\quad \mu_S\ge0.
$$

Dotting each vector with $h\ge0$ bounds the preactivation by zero for either coefficient. The [verifier](../src/recursive_relu_bound.py) searches for multipliers numerically and then checks their ranges and every inequality as exact fractions. Seven other positive terms gave $2^7=128$ subsets and **4,096 verified inequalities**. The smallest clearance was approximately $9.62\times10^{-6}$.

This gives a concrete identification limit. Every value between zero and the original coefficient gives the same function. The source and destination can each fire on their own, but cannot fire together. Even a perfect input–output oracle cannot distinguish those parameterizations.

## From factors to an all-input result

The [independent audit](../src/evaluate_recursive_relu.py) loads the exported rational ring, reconstructs the four matrices and matches rows or columns by exact positive proportionality. In aligned hidden coordinates the check is

$$
\hat A=S_1 A,\quad
\hat B=S_2 B S_1^{-1},\quad
\hat C=S_3 C' S_2^{-1},\quad
\hat D=D S_3^{-1},
$$

where each $S_i$ permutes coordinates and scales them by positive factors. $C'$ is $C$ with the certified invisible entry removed. For example, matching columns of $\hat D$ to columns of $D$ gives the inverse third-layer scales. The audit matched all 32 directions at each of three stages and verified all 1,023 exposed third-map entries. The identities imply equality for all real inputs because $\rho(S_i z)=S_i\rho(z)$ and the preceding proof covers the omitted entry. The software evaluates rational inputs exactly.

The audit also recomputed every exact response from the teacher. On 64 additional integer inputs, zero and 96 exact switch-boundary inputs, one per hidden unit, the ring made **0 errors in 5,152 scalar comparisons**. These checks exercise execution and boundary behavior. The factor identities and inequalities establish the universal result.

## Lattice execution and numerical accuracy

The [runtime](../src/recursive_relu_lattice.py) has two representations. On the exact 32-site ring, each site receives one traveling signal per tick, multiplies by its current tape entry, adds to its accumulator, and passes the signal to its neighbor. After 32 ticks the accumulator becomes the next signal. The first three stages apply ReLU at that boundary. Positive row factors are absorbed into the next stage so the runtime can operate on integers until final rescaling. Four stages take **128 ticks**.

The oscillator compiles each map into a sequence of adjacent rotations and signed gains. The phase controls the three gate times. It stores **4,096 scalar coefficients** and runs for **492 ticks**. The teacher also has 4,096 coefficients. The exact JSON occupies 82,332 bytes and each oscillator archive 33,512 bytes. The teacher weights alone occupy 32,768 bytes in binary64. This is a change in execution structure with no demonstrated storage or speed advantage.

On 4,096 fresh Gaussian vectors, the error is the Frobenius norm of the output difference divided by the norm of the teacher output.

| External observations | Oscillator FP64 | Oscillator FP32 | Largest absolute difference in FP64 |
|---|---:|---:|---:|
| Exact rational | $3.63\times10^{-15}$ | $1.10\times10^{-6}$ | $7.33\times10^{-15}$ |
| Ordinary FP64 | $2.53\times10^{-8}$ | $1.21\times10^{-6}$ | $6.98\times10^{-8}$ |

The exact arithmetic guarantee applies only to the rational program. The FP64-only result is empirical. In the exact-derived oscillator, disabling the first, second or third gate separately gave relative errors of 0.760, 0.982 and 3.664 respectively. Disabling all three gave 2.929. A least-squares linear predictor fitted on a separate set of 4,096 examples gave 0.888. All three nonlinear stages materially affect the computation.

## Does the procedure transfer to other teachers?

The [replication script](../src/replicate_recursive_relu.py) trains three independent teachers with identical settings using new seeds. It collects exact responses, replays the observations in memory, exports the ring and checks its rational matrices against the trained weights. The primary run alone has the full saved transcripts, independent subprocess rebuild and numerical benchmarks. The replication runs retain summaries.

| Training seed | Standard queries | What happened | All-input proof |
|---|---:|---|---|
| 18001, development | 29,496 | 99 regions, 1,023 exposed weights and one proven invisible | Yes |
| 18101 | 35,769 | 84 regions exposed all 1,024 weights | Yes |
| 18102 | 47,653 | 32 second-layer directions and 31 of 32 output directions | No |
| 18103 | 42,717 | 32 second-layer directions and 29 of 32 output directions | No |

The standard scan stopped after at most 120 interior chords. We then tried an [extended scan](../results/relu_18/extended.json) on the two incomplete cases, retaining the [original outcomes](../results/relu_18/replications.json). It uses deeper bisection and probes that reward a single second-layer unit while penalizing the sum of competing positive activations. It also retains the endpoints of third-layer switches as candidate regions.

* **18102** reached all 32 output directions. After 60,881 queries, 116 regions exposed 1,009 coefficients. The bound could not certify the 15 omitted entries. This result is unresolved. A failed sufficient condition does not show that the coefficients affect the output.
* **18103** reached 31 output directions in 280 interior chords and 113,013 queries. The scan stopped before solving for the third map.

This is evidence that recursive recovery is possible for some three-ReLU networks. **One of the three additional teachers passed.** The four results are too few to estimate a success rate. There is also no general depth guarantee. A deeper network may lack an accessible region on which the recovered prefix has all its gates open. A direction can be too rare to find, or a connection can be unidentifiable even with unlimited external queries. The proof for the development teacher distinguishes these two phenomena.

The next useful question is how to recover a function when the full set of output directions cannot be isolated. One test would project observed outputs onto the complement of the already recovered directions and search for inputs where that residual changes. This would give a measurable target for discovering the missing direction in seed 18103. The current result relies on square, invertible maps and piecewise-linear homogeneous gates. It does not establish exact extraction of a transformer or a compact autonomous oscillator law.

## Reproduce the experiment

From the study directory with Python 3.12 and NumPy 2.3.5, run the following to replay both saved transcripts in isolation, rerun the audit and rebuild the offline viewer.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_recursive_relu.py
& $py -B src/evaluate_recursive_relu.py
& $py -B src/view_recursive_relu.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

To regenerate the primary checkpoint and captures, run the next block before the checks above. The adaptive paths depend on floating-point calculations. Different numerical stacks can choose different probes.

~~~powershell
& $py -B src/recursive_relu_teacher.py
foreach ($mode in 'exact','float64') {
    $dir = "results/relu_18/$mode"
    & $py -B src/observe_recursive_relu.py $mode
    & $py -B src/recursive_relu_identify.py "$dir/observations.json.gz" $dir
}
& $py -B src/replicate_recursive_relu.py
& $py -B src/replicate_recursive_relu.py --extended
~~~

Run the exported programs with the teacher disconnected as follows.

~~~python
from pathlib import Path
import numpy as np
from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, run

root = Path("results/relu_18")
ring = ExactProgram.load(root / "exact/exact_ring.json")
mesh = Program.load(root / "exact/oscillator.npz")
from_fp64 = Program.load(root / "float64/oscillator.npz")
x = np.arange(32) - 16
reference = np.asarray(ring.run(x), dtype=float)
np.testing.assert_allclose(run(mesh, x), reference, atol=1e-12, rtol=1e-12)
print(np.linalg.norm(run(from_fp64, x) - reference) / np.linalg.norm(reference))
~~~
