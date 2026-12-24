# Experiment 16 · Recovering a hidden ReLU layer from inputs and outputs

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_15.md) · [Next](EXPERIMENT_17.md)

**We recovered all 32 hidden units of a trained network from 633 exact input–output pairs.** The extracted local ring implements the same real function for every input, including points exactly on a switch. Ordinary FP64 observations gave **9.77 × 10⁻¹²** relative error on 4,096 new inputs using the oscillator lattice.

[Interactive line scans](../results/relu_16/index.html) · [Results and diagnostics](../results/relu_16/evaluation.json) · [Observations alone](../results/relu_16/exact/observations.json) · [Exact ring](../results/relu_16/exact/exact_ring.json) · [Oscillator program](../results/relu_16/exact/oscillator.npz) · [Reproduce](#reproduce)

We made one architectural choice beyond [the linear experiment](EXPERIMENT_15.md). There is **one layer of coordinatewise ReLUs** between two square, learned linear maps. The 32 hidden coordinates can each switch independently. There are no biases. The extraction algorithm knows the function class, dimensions and activation. It can choose its inputs adaptively and observe the full output vector. It has no access to the actual weights, labels, derivatives, preactivations or hidden states.

The distinction between an exact observation and a rounded one matters. For the main exact trial the teacher returned rational values of its stored binary64 coefficients under real arithmetic. We also queried the ordinary floating-point implementations and a separate fixed-point control. All four programs were rebuilt in a fresh directory from the compiler code and saved observations alone.

## What changes with one nonlinearity?

Write the teacher as

$$
f(x)=B\,\mathrm{ReLU}(Ax)=\sum_{i=1}^{32}b_i\,\max(a_i^\top x,0)
$$

where $a_i^\top$ is row $i$ of $A$ and $b_i$ is column $i$ of $B$. Each row defines a hyperplane across which that unit switches. Its column tells us how the output vector changes when the unit turns on.

The [previous linear compiler](../src/linear_lattice.py) could identify the entire map from its responses to basis vectors. Reusing that shortcut here gave **99.53% relative error**. A least-squares linear fit without an intercept on 4,096 separate Gaussian inputs still gave **70.63%**. Recovering the changes in slope is essential.

### 1. Find each hidden switch

Choose two input directions $u,v$ and follow the two straight segments $u\to v$ and $v\to -u$. For a hidden row $a_i^\top$, the three endpoint projections are $p,q,-p$. If neither is zero, the signs switch exactly once across the two segments.

For any subinterval with input endpoints $l,r$, take the vector difference

$$
\Delta(l,r) = f(l)+f(r)-2f((l+r)/2).
$$

A scalar ReLU with endpoint preactivations $p_i=a_i^\top l$ and $q_i=a_i^\top r$ gives zero when both are on the same side of zero. If they have opposite signs, it gives $\min(|p_i|,|q_i|)$. Consequently

$$
\Delta(l,r)=\sum_{i:p_iq_i<0} b_i\,\min(|p_i|,|q_i|).
$$

The [identification code](../src/relu_identify.py) subdivides only intervals with a nonzero difference. At any one refinement depth the interval interiors are disjoint. A single hidden unit can contribute on at most one such interval across the two segments. Finding **32 nonzero intervals** with only 32 units therefore forces exactly one contributing unit in each. For this teacher, the 32 columns of $B$ were also linearly independent, ruling out cancellation of active terms.

In the exact run the active interval counts by depth were

~~~text
2 → 4 → 8 → 15 → 21 → 27 → 28 → 29 → 29 → 29 → 29 → 30 → 31 → 32
~~~

There were 16 switches on each segment. The scan used 569 distinct endpoint and midpoint evaluations. The remaining 64 calls were positive and negative basis queries. We count each vector input once per call, even on failed attempts. The viewer’s 401 display samples per segment were generated after extraction and never used for identification.

### 2. Recover the output directions

On an isolated interval $\Delta$ is a positive multiple of a single column. Normalize by its largest absolute coordinate to get $\widehat b_j$. This preserves the direction and sign. For numerical stability we use the largest measured difference among intervals known to contain only that same switch. We can identify such intervals by tracing the isolated leaves back up the subdivision tree.

The result is a matrix $\widehat B$ whose columns have an unknown ordering and positive scales. We do not need to guess either.

### 3. Recover the input directions

The scalar identity $\mathrm{ReLU}(z)-\mathrm{ReLU}(-z)=z$ gives

$$
f(x)-f(-x)=BAx.
$$

Querying $e_j$ and $-e_j$ for every coordinate gives every column of $M=BA$. Solve $\widehat B\widehat A=M$. The exact branch uses integer elimination with checked divisions followed by rational back substitution. The floating-point branches solve in FP64.

### 4. Prove equivalence for all inputs

For some permutation $\pi$ and positive factors $s_j$, we recovered $\widehat b_j=b_{\pi(j)}/s_j$. Since $\widehat B$ is invertible, the unique solution above has rows $\widehat a_j^\top=s_j a_{\pi(j)}^\top$. Each corresponding term then satisfies

$$
\widehat b_j\,\max(\widehat a_j^\top x,0)
=\frac{b_{\pi(j)}}{s_j}\max(s_j a_{\pi(j)}^\top x,0)
=b_{\pi(j)}\max(a_{\pi(j)}^\top x,0).
$$

Summing proves equality everywhere, including at the origin and on intersections of switching hyperplanes. Negative rescaling does not have this property. The observations determine this teacher up to those positive rescalings and the ordering of hidden units, given the model assumptions.

## The extracted dynamics

We built two ways to execute the recovered maps. Neither calls the teacher during inference.

**Exact arithmetic ring.** Each of the 32 sites holds two local coefficient sequences, a traveling value and an accumulator. On the first pass, site $i$ receives input coordinate $i-t\bmod 32$ at local tick $t$ and multiplies it by the corresponding entry of row $i$ of $\widehat A$. Inputs advance one site per tick. When the row sum is complete, the site replaces the traveling value with the positive part of that sum and clears its accumulator. The second pass uses $\widehat B$ and keeps the signed result. This takes **64 ticks**. The rule and wiring are fixed and the program supplies the local coefficients. [Exact runtime](../src/exact_relu_ring.py)

**Oscillator chain.** Each recovered matrix is compiled into 992 neighboring rotation angles and 32 signed gains as in Experiment 15. After the first 123 ticks a local mask clips each negative value to zero. A second 123 ticks produces the output. The sitewise rectifier is a specified primitive in the update rule. Pure linear oscillations cannot generate this kink with fixed linear input and output maps. Disabling the rectifier increased relative error to **99.19%** on the exact-observation program.

The teacher and packed oscillator program both store **2,048 scalars**. The oscillator file is 17,128 bytes and the main exact ring file is 99,680 bytes. The arithmetic certificate uses large rational coefficients. This experiment establishes functional extraction and local execution. It provides no parameter compression or speedup.

## Results and independent checks

Relative error is the Frobenius norm of the batch output difference divided by the norm of the reference outputs. Every row below uses the same 4,096 fresh Gaussian inputs. The two right columns change arithmetic in the oscillator runtime. Each row starts from its own saved observation transcript.

| Teacher response | Queries | Attempts | Depth | FP64 execution | FP32 execution |
|---|---:|---:|---:|---:|---:|
| Exact rational | 633 | 1 | 13 | 2.898e-15 | 6.688e-7 |
| Ordinary FP64 | 633 | 1 | 13 | 9.769e-12 | 6.773e-7 |
| Ordinary FP32 | 1068 | 2 | 8 | 7.648e-4 | 7.648e-4 |
| Fixed-point weights, FP64 API¹ | 399 | 1 | 9 | 3.053e-15 | 6.601e-7 |

¹ The fixed-point control rounds the teacher’s two weight matrices to multiples of $1/256$ before querying. Its row uses that modified teacher as the reference. The resulting program differs from the original teacher by **0.903%** on the same inputs.

- **Exact responses.** We treated the learned weights as their exact stored dyadic values and evaluated the teacher with integer arithmetic. The reloaded ring matched all 32 normalized pairs of rows and columns against the private teacher in a separate audit. The oscillator’s remaining discrepancy comes from numerical factorization and execution.
- **Ordinary FP64 and FP32.** The teacher used the specified precision for weights, inputs and arithmetic. The FP32 outputs are compared to the original FP64 teacher in the table. Against the FP32 teacher itself the relative error was 7.648e-4. The first FP32 scan lost weak changes of slope to rounding. A second pair of directions succeeded. The error difference between the two runs includes the change in scan paths.
- **Fixed-point control.** The ordinary FP64 teacher returned exactly representable results on all 399 chosen inputs for this control. We verified each response against rational arithmetic after fitting. These ordinary outputs sufficed for a second exact recovery. This guarantee depends on the inputs and weights used.

The [independent audit](../src/evaluate_relu.py) loaded the already-saved ring. It matched each recovered outgoing column to a unique normalized teacher column and checked the corresponding incoming row with the inverse compensation. It also checked the product identity, every claimed interval and every exact transcript response. For each of the two exact programs it compared 64 fresh signed integer vectors, 32 inputs placed exactly on individual switching boundaries, and the origin. Both returned **zero mismatches across 3,104 scalar comparisons**. The all-input guarantee comes from the algebraic identities and exact parameter correspondence. The finite tests check the implementation.

[Training record](../results/relu_16/training.json) · [Exact scan](../results/relu_16/exact/scan.json) · [FP64 scan](../results/relu_16/float64/scan.json) · [FP32 retries](../results/relu_16/float32/scan.json) · [Fixed-point scan](../results/relu_16/fixed/scan.json)

## Scope and limitations

- We tested one trained square network and its rounded variant. The learned input and output matrices both had condition number about 1.34. Near-dependent output directions can make the linear solve far less reliable.
- The method uses **active input queries** with known architecture and unrestricted vector outputs. A passive sequence, a scalar class label, or a token stream does not automatically supply these observations.
- A boundary at an endpoint or subdivision point can escape the test. Coincident crossings may be inseparable. We cap refinement at depth 18 and try up to four direction pairs. In rounded arithmetic we keep a difference when its largest absolute coordinate exceeds 32 machine epsilons times the largest output magnitude of the three samples. Numerical detections alone cannot certify exact equality.
- Biases invalidate the simple odd-part identity. Additional nonlinear layers can introduce multiple crossings along the same line. A rectangular or singular output map needs another identification argument. The result gives no general extraction guarantee for arbitrary nonlinear functions.
- ReLU is imposed in the runtime. An open question is whether a common physical interaction law can realize that operation without an explicit rectifier. Another clean next comparison would add a second ReLU layer while keeping the same query interface.

## Reproduce

The [teacher](../src/observe_relu.py) was trained from independently initialized orthogonal matrices on 4,096 synthetic Gaussian inputs from a separate random ReLU target. Full-batch Adam updated both matrices for 1,200 steps. The relative error against that target on fresh inputs was 2.314e-8. The extraction reference is the trained teacher. Seed 16001 controls training, 16002 the scan and 16003 the fresh numerical cases.

From the study directory, use Python and NumPy on CPU. To test extraction **from recorded observations alone**, run the first block. The [verification script](../src/verify_relu.py) copies the three compiler modules and the current transcript into a fresh temporary directory. It compares all four rebuilt scan records and oscillator arrays, plus both exact ring programs, with the saved artifacts. This bitwise replay check assumes the same numerical libraries.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_relu.py
~~~

To retrain the teacher and regenerate the measurements and viewer, use the following commands. Each identification process reads only one transcript. The final evaluation loads the private weights after the programs have been exported.

~~~powershell
& $py -B src/observe_relu.py
foreach ($mode in 'exact','float64','float32','fixed') {
    $dir = "results/relu_16/$mode"
    & $py -B src/relu_identify.py "$dir/observations.json" $dir
}
& $py -B src/evaluate_relu.py
& $py -B src/view_relu.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

Run either saved program on its own with the following code.

~~~python
from pathlib import Path
import numpy as np
from exact_relu_ring import ExactProgram
from linear_lattice import Program
from relu_identify import run

folder = Path("results/relu_16/exact")
x = np.arange(32) - 16
ring = ExactProgram.load(folder / "exact_ring.json")
oscillator = Program.load(folder / "oscillator.npz")
reference = np.array(ring.run(x), dtype=float)
np.testing.assert_allclose(run(oscillator, x), reference, atol=1e-12, rtol=1e-12)
~~~
