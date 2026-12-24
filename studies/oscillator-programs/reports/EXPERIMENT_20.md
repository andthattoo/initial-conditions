# Experiment 20 · Can adaptive extraction reach a fourth nonlinear layer?

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_19.md) · [Next](EXPERIMENT_21.md)

**Yes for seed 20001.** A 32-site ring recovered from external observations computes the same function as a trained four-ReLU network on every real input. The final five unmeasured connections were set to zero and proved removable together within each affected row. A separate replication tests how far the procedure generalizes.

[Inspect the recovery stages](../results/relu_20/index.html) · [Measurements and proof summary](../results/relu_20/metrics.json) · [Probe history](../results/relu_20/scan.json) · [Exact ring](../results/relu_20/exact_ring.json) · [Oscillator](../results/relu_20/oscillator.npz)

## What changed with depth

The [teacher](../src/fourth_teacher.py) has four hidden layers of 32 ReLUs, five square weight matrices and no biases. With $\rho(t)=\max(0,t)$ the function is

$$
f(x)=E\,\rho(D\,\rho(C\,\rho(B\,\rho(Ax)))).
$$

We kept the [previous experiment's](EXPERIMENT_19.md) synthetic training protocol. Independently initialized orthogonal maps define the target and initial teacher. The teacher used 4,096 Gaussian training examples, 1,800 full-batch Adam updates and seed 20001. Its relative error against the synthetic target was 0.3103 in training and 0.3288 on fresh inputs. The extraction target is the **trained teacher**, including its errors. There was no separate lattice training.

| Primary run | Result |
|---|---:|
| External vector queries | 49,542 |
| Distinct inputs | 48,956 |
| Matched hidden directions | 128 / 128 |
| Matched coefficients of $C$ | 1,024 / 1,024 |
| Matched coefficients of $D$ | 1,019 / 1,024 |
| Additional $D$ entries certified removable | 5 |
| Exact scalar comparisons | 6,176 |
| Mismatches | 0 |

The [collector](../src/observe_fourth.py) receives the exact output vector for each chosen input on a $2^{-30}$ grid. We know the architecture, width, activation and arithmetic format. The oracle evaluates the real map of the stored binary64 coefficients using integers and powers of two. Input–output queries include finite differences and repeated points. The count excludes development trials, offline replay, auditing and the separate teacher.

The [extractor](../src/fourth_identify.py) uses no checkpoint, gradient or internal activation. We [rebuilt the programs in isolation](../src/verify_fourth.py) from the [saved transcript](../results/relu_20/observations.json.gz) and compiler code. The exact tape, scan log and the two rotation arrays and gain array were identical. A separate [audit](../src/evaluate_fourth.py) uses the original matrices to establish the all-input claim. Finite observations alone cannot provide this guarantee for an unrestricted unknown function.

## 1. Recover a prefix and assemble partially visible planes

Within one region of constant signs, write $M_k$ for the diagonal binary masks. Local slopes satisfy

$$
J = E M_4 D M_3 C M_2 B M_1 A.
$$

Differences of outputs on either side of a switch estimate the change of this linear map. We reuse the repeated input-normal search from Experiment 19 to identify $A$ and then $G=BA$ in the region $Ax>0$. Hats and the positive coordinate transformations are suppressed below. It took 13,745 queries to recover these two maps.

The [third-layer scan](../src/fourth_scan.py) first solves linear programs for points where $Ax>0$ and $Bx_1>0$, with $x_1=\rho(Ax)$. Here a third-layer switch changes the slope by an outer product with right factor $C_{i:}G$. All 32 input coordinates of that row are accessible. Yet only **12 of 32 planes** appeared in this restricted scan.

When we allow the second gates to vary, a single third-layer switch has

$$
\Delta J=\pm (E M_4 D_{:i})\,(C_{i:} M_2 G).
$$

Right multiplication by $G^{-1}$ gives a scaled fragment of $C_{i:}$, limited to active second gates. The extractor merges fragments when their ratios on two shared nonzero coordinates match exactly, then checks every other shared coordinate. A single shared entry can always be matched by rescaling and gives insufficient evidence. Probes near missing gate boundaries seek new overlaps.

There is an important precision assumption. For a midpoint gap $f(l)+f(r)-2f((l+r)/2)$, the extractor divides the integer vector by its common factor and measures the maximum coordinate bit length. In the first two layers' positive region, a final switch has a single output column as its direction, while a third switch generally contains a sum of products through another matrix. The scan uses fewer than 90 bits for candidate final directions and 90 through 147 bits for candidate third switches. These are empirical filters for this arithmetic format. They can fail with different weights, coincident switches, precision or noise. The subsequent exact checks are essential.

| Stage | Observation |
|---|---|
| First two layers open | 12 complete third-plane candidates and 5 output directions |
| Vary the second mask | 32 third rows covering 930 coefficients and 29 output directions |
| Two targeted search rounds | 1,022 then 1,023 third-map coefficients |
| Later repair from deeper equations | All 1,024 third-map coefficients |

To orient the third rows, we evaluate one local slope in the open region. The $i$-th column of $JG^{-1} C^{-1}$ should vanish for a closed third gate and be visible when open. This proposes a choice of sign. It assumes the candidate matrix is invertible and the downstream derivative is informative. We repeat the orientation after correcting the missing coefficient.

## 2. Let deeper observations correct earlier estimates

The [output search](../src/fourth_search.py) uses the recovered prefix to design inputs that emphasize one third-layer unit and penalize others. It projects each output off the span of the known columns of $E$. Searching from a large residual toward a small one raised the direction count from 29 to 31 and then 32, at 48,141 cumulative queries.

Set $v(x)=\rho(C\rho(B\rho(Ax)))$ and $u(x)=E^{-1}f(x)$. Every observation for which $u_i(x)>0$ supplies the linear equation

$$
D_{i:}v(x)=u_i(x).
$$

A positive pair $u_i,v_j$ reveals that $D_{ij}$ participates in the equation. It can take many independent equations to determine that coefficient. The [fourth-layer search](../src/fourth_complete.py) tracks both coactivation and rank, uses pivoted QR to select equations, and asks for nearby inputs when the equations are dependent. The [exact solver](../src/fourth_exact.py) clears denominators and solves the selected systems by fraction-free elimination.

Initially 892 pairs appeared together, giving only 857 independent equations across all rows. Additional probes raised the apparent rank to 1,013. The largest disagreement among active output equations still reached $8.40\times10^{-3}$. An earlier zero fill in $C$ was wrong. We searched the enlarged pool of observations for a chord that exposes that missing coordinate, recovered its value, then recomputed the third states. On the **same 1,629 samples**, the disagreement fell to $3.91\times10^{-14}$ and the inferred rank changed to 1,012. One apparent active pair had been an artifact of the earlier estimate.

This is why the algorithm revisits earlier layers. Freezing an incomplete prefix can make the next layer appear internally inconsistent even with perfect observations.

## 3. Use a failed bound to choose the next input

The projected search seeks a positive destination while bringing a missing source just above zero. The following mixed-integer search constrains its preactivation to $2\times10^{-5}$ on a normalized slice, using the recovered maps $B,C$ and a provisional estimate of a row of $D$. Together these steps brought the independent equation count to 1,018.

The [bound search](../src/fourth_bound.py) then ran on the **inferred candidate only**. One attempt to prove inactivity failed on a particular region. The relaxed optimization supplied a point near the source's boundary. The algorithm perturbed it by four small steps towards the positive side and queried the external teacher. One new equation identified entry $(29,18)$ of $D$ in one-based recovery order. The other five entries retained the initial zero fill.

The [early-stopping control](../src/fourth_ablation.py) removes just this newly recovered coefficient. It compares exact output vectors against the final certified ring.

| Inputs | Early ring disagreements |
|---|---:|
| 4,096 fresh Gaussian vectors | 0 |
| Four final challenge probes | 1 |

The largest scalar difference on the challenge was $1.42\times10^{-6}$. The equality on random inputs was exact in rational arithmetic. A single counterexample disproves functional equality even when the error is small. These [selected probes](../results/relu_20/ablation.json) do not estimate how frequent such inputs are.

## 4. Prove what the five remaining entries cannot change

After export, the [private verifier](../src/evaluate_fourth.py) matched $A,B,C$ and the output columns of $E$ by exact positive proportionality and bijective permutations. It undid these coordinate changes before comparing $D$. The five differing coefficients belong to two receiving units. Each affected row is checked with all its substitutions applied together. The original weights and corresponding replacements are recorded in [metrics.json](../results/relu_20/metrics.json).

For a nonnegative first-layer state $h$ let $z=\rho(Bh)$. Compare the fourth gate $\rho(w\,\rho(Cz))$ with its modified version. If all changed sources are closed, their contributions vanish. For each changed source $j$ on the cone $C_{j:}z\ge0$, prove that both versions of the receiving gate remain off. Where one row dominates the other componentwise, an upper bound on the larger one suffices.

The [earlier bound](../src/adaptive_bound.py) over all $z\ge0$ works for some cones. For others, it admits points unreachable through $B$. The deeper certificate partitions selected $B$ and $C$ gate signs. In a branch, let $U$ have rows $B_{k:}$ for active second gates, zero for inactive ones and the positive part of $B_{k:}$ for undecided gates. Then $Bh\le z\le Uh$. On the third layer, bound undecided positive terms by their positive coefficients and negative terms by scaled linear forms as in [Experiment 19](EXPERIMENT_19.md). The resulting fourth preactivation is bounded above by $(q+\theta T)z$, where $T$ also includes valid sign constraints.

The verifier searches for nonnegative multipliers $a,d$ such that

$$
q+\theta T+a-d\le0,\qquad dU-aB\le0.
$$

These inequalities suffice because adding $a(z-Bh)+d(Uh-z)$ only increases the bound. Dotting the two coefficient inequalities with $z,h\ge0$ proves the gate is closed. Every accepted bound is rechecked using integers or fractions and the split half-spaces cover the original region. The audit verified **30,528 componentwise inequalities** across both affected rows. A failed bound would leave the claim unresolved.

Positive homogeneity of ReLU makes the remaining permutations and positive rescalings immaterial. Combining the coefficient identities and the two gated-row certificates proves the same real function for every input. The implementation evaluates rational inputs exactly. It also checked all 49,542 recorded response vectors and tested 64 fresh integer vectors, zero, and 128 exact switch-boundary vectors, one per hidden unit.

## 5. Replication and limits

The [unchanged procedure](../results/relu_20/replication.json) stopped at 15,499 queries on independently trained seed 20002. The issue is geometric. The initial recursion requires a nonnegative $h$ for which $Bh>0$. A vector $y\ge0$ with $y^\mathsf{T}B<0$ rules this out. Otherwise $y^\mathsf{T}Bh$ would have to be both positive and nonpositive. We found such a vector for the inferred prefix and verified a second witness directly against the trained matrix with exact arithmetic. The [replication record](../results/relu_20/masked.json) includes the multipliers.

A [fallback](../src/fourth_masked.py) chose a fixed sign region with 29 second-layer gates open at the specified margin. Six rounds reached 31 third-layer fragments and 23 output directions after 58,530 queries. The remaining direction was unresolved. This establishes that the fully open region is impossible on that teacher. It leaves open whether another probe strategy can recover an equivalent program. Neither the frozen run nor this follow-up earned a certificate.

The primary run establishes existence for one four-layer network. A general recursion would have to operate across overlapping regions even when a full intermediate layer cannot open. Other limitations include assumed square maps, bias-free ReLUs, sufficient accessible rank, and the bit-length filters used for exact outputs. Rounded or noisy observations were not tested.

## 6. Lattice execution

The [arithmetic ring](../src/recursive_relu_lattice.py) has 32 sites. Each stage shifts a traveling signal one site per tick while the sites accumulate weighted products. The first four stage boundaries apply ReLU. Five passes take **160 ticks**. An alternative neighboring-rotation program takes 615 ticks. It stores 5,120 scalar parameters, equal to the original teacher's coefficient count. No storage or speed advantage is established.

| Execution on 4,096 fresh inputs | Relative Frobenius error |
|---|---:|
| FP64 oscillator | $5.72\times10^{-15}$ |
| FP32 oscillator | $1.35\times10^{-6}$ |
| Linear least-squares baseline | 0.886 |
| Oscillator with fourth gate disabled | 3.094 |

These are floating-point execution measurements from a program extracted using exact observations. Only the rational ring carries the all-input guarantee.

## Reproduce the experiment

Use Python 3.12 with NumPy 2.3.5 and SciPy 1.16.3. From the study directory, verify and evaluate the saved programs with the following commands.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_fourth.py
& $py -B src/evaluate_fourth.py
& $py -B src/fourth_ablation.py
& $py -B src/view_fourth.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

To regenerate the primary run and both replication attempts, run these first. Floating-point search and solver choices can change the adaptive path on another numerical stack. Replay explicitly checks the requested inputs.

~~~powershell
& $py -B src/fourth_teacher.py
& $py -B src/observe_fourth.py
& $py -B src/fourth_identify.py results/relu_20
& $py -B src/replicate_fourth.py
& $py -B src/replicate_fourth.py --masked
~~~

To execute both programs without loading a teacher, use the following.

~~~python
from pathlib import Path
import numpy as np
from linear_lattice import Program
from recursive_relu_lattice import ExactProgram, run

folder = Path("results/relu_20")
ring = ExactProgram.load(folder / "exact_ring.json")
oscillator = Program.load(folder / "oscillator.npz")
x = np.arange(32) - 16
y = np.asarray(ring.run(x), dtype=float)
np.testing.assert_allclose(run(oscillator, x), y, rtol=1e-12, atol=1e-12)
~~~
