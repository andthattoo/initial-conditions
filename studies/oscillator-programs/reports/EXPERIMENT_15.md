# Experiment 15 · Can an eight-layer linear network run as a lattice?

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Next](EXPERIMENT_16.md)

**Yes.** We trained eight dense, bias-free linear layers of width 32. We then used 32 input–output pairs to compile the entire network into a chain of neighboring rotations and one step of signed gains. After 123 ticks its relative error over the full operator was **1.403 × 10⁻¹⁵** in double precision. A second construction using exact arithmetic matched **all 1,024 coefficients exactly**.

[Replay one input](../results/linear_15/index.html) · [Measured results](../results/linear_15/evaluation.json) · [Trained teacher](../results/linear_15/teacher.npz) · [Rotation program](../results/linear_15/span8.npz) · [Exact ring program](../results/linear_15/exact_ring.json) · [Run locally](#run-locally)

The equivalence is between the input and the final output at a specified time. Compiling each layer separately also recovers the intermediate teacher states at the corresponding boundaries. From the final map alone there are infinitely many possible choices of hidden layers.

## What we recovered

For column vectors the trained network computes

$$
f(x)=W_8W_7\cdots W_1x=Ax,\qquad A\in\mathbb R^{32\times32}.
$$

Apply the teacher to the 32 standard basis vectors. Response $f(e_j)$ is column $j$ of $A$. This is all the floating-point compiler sees. It uses no labels, derivatives, latent states or weight tensors for a global extraction. No gradient updates train the lattice. The exact-arithmetic control below separately reads the stored weights to obtain unrounded responses.

Each of the 32 sites starts with one input coordinate. Any one tick can pass information at most one edge along the open chain. A site may change its own amplitude and exchange it with an adjacent site. At the end we read each site directly, in the original coordinate order. There is no dense input adapter or output decoder.

### Why 992 local angles and 32 gains suffice

Factor the recovered matrix as $A=U\Sigma V^\top$. Each of $U,V$ is orthogonal. To reduce an orthogonal matrix $Q$, eliminate entries below the diagonal, one column at a time, moving upward within each column. Each operation acts on two neighboring rows using

$$
R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix}.
$$

For the pair $(a,b)$ in the column being eliminated choose $\cos\theta=a/r$ and $\sin\theta=-b/r$ with $r=\sqrt{a^2+b^2}$. The pair becomes $(r,0)$. For $r=0$ take the identity. The resulting triangular orthogonal matrix must be a diagonal sign matrix, so $E_Q Q=D_Q$ for the sequence of rotations $E_Q$. Consequently

$$
A = E_U^\top\,\underbrace{D_U\Sigma D_V}_{\text{signed gains}}\, E_V.
$$

This identity establishes exact real-arithmetic equivalence, including singular matrices. There is no division by a singular value. The angles and floating-point arithmetic introduce roundoff in the executable program.

| Ticks | What happens | Coefficients |
|---|---|---:|
| 1–61 | Rotate neighboring pairs to apply $E_V$ | 496 angles |
| 62 | Apply the signed gains independently at all sites | 32 gains |
| 63–123 | Reverse and invert the rotations for $E_U$ | 496 angles |

With zero-based column $c$ and lower row $r$, schedule its elimination at tick index $2c+n-1-r$. Operations sharing a tick use disjoint pairs. Overlapping row operations retain their original ordering, so the reordered product is the same. Each half takes $2n-3$ ticks for $n\ge2$.

### Is the program part of the initial state?

Yes, in the chain implementation. Every site and edge holds a cyclic sequence of local coefficients, called a tape. The initial signal contains the input. The initial tapes contain the compiled model. The same update is used on every tick.

$$
\Phi(x,P)=\left(L(P_0)x,\operatorname{shift}(P)\right), \qquad
\Phi^{123}(x,P_A)=(Ax,P_A).
$$

$L(P_0)$ uses only the current tape heads. Each local tape advances independently and returns to its starting position after one period. The runtime never queries the teacher or receives subsequent commands. For a fixed program the signal evolution is linear. The joint signal–program update includes multiplication by the program and is nonlinear in the joint state.

There is also a **time-independent linear implementation** with fixed spatial couplings. It lays out the stages on a 124 × 32 grid. At each tick every row simultaneously receives the previous row’s locally mixed values. The first row receives zero after initialization. An input pulse arrives at the last row after 123 updates. The measured map error was 1.403e-15. This version trades time-varying tape heads for 3,968 signal sites and spatially varying coefficients.

[Compiler, chain and fixed grid](../src/linear_lattice.py) · [Training and measurements](../src/experiment_linear.py)

## How well do independently extracted blocks compose?

We held the trained teacher fixed and changed how many consecutive layers we compiled together. Every program was saved, reloaded and run independently. Map error means $\|\widehat A-A\|_F/\|A\|_F$. Cases error uses the same ratio on a batch of 4,096 fresh Gaussian inputs. The FP32 column rounds the program and executes it in single precision, comparing the result to the double-precision teacher.

| Layers per program | Programs | Basis inputs¹ | Stored scalars | Ticks | Map · FP64 | Cases · FP64 | Map · FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 256 | 8192 | 984 | 5.420e-15 | 5.440e-15 | 1.033e-6 |
| 2 | 4 | 128 | 4096 | 492 | 3.521e-15 | 3.586e-15 | 7.106e-7 |
| 4 | 2 | 64 | 2048 | 246 | 3.433e-15 | 3.465e-15 | 5.210e-7 |
| 8 | 1 | 32 | 1024 | 123 | 1.403e-15 | 1.497e-15 | 3.603e-7 |

¹ The group comparisons require access to each group as a callable. Each receives 32 basis vectors. Only the eight-layer global program uses the end-to-end teacher alone.

Even with eight separately compiled programs, the largest relative map error across the eight intermediate boundaries was 5.420e-15. Composition itself produced no substantial loss here. For a nonlinear teacher, success on basis inputs would no longer determine the responses between them.

**What the coefficient count means.** The original eight layers have 8,192 weights. The packed global program uses 1,024 scalars, an eightfold reduction. A single dense 32 × 32 product already achieves the same count. The local construction demonstrates a different way to execute the map. It does not show extra compression over dense multiplication or a speedup. With FP64, the original weights occupy 65,536 bytes and the packed program holds 8,192 bytes of scalar data (8,936 bytes in the file). The reference code expands it to 7,749 tape slots including idle zeros and ones. It also materializes temporary arrays. File size, signal memory and execution cost are distinct.

## Can oscillations alone do it?

A pair rotation is the exact unit-time flow of $\dot a=-\theta b,\ \dot b=\theta a$. Every such step preserves the sum of squares. Our teacher has singular values from about 0.2 to 1.8, so it changes norms differently along different directions.

For any orthogonal map $Q$, expanding $\|A-Q\|_F^2$ leaves the cross term $\mathrm{tr}(\Sigma U^\top QV)$. Each diagonal entry of $U^\top QV$ is at most one, so $Q=UV^\top$ achieves the minimum error. Allowing one global scale gives the optimum scale $\mathrm{mean}(\sigma_i)$. A second restriction is translation symmetry. A single-channel linear ring with a rule identical at all sites, no site-specific program, and direct input and output commutes with cyclic shifts. Every such map is circulant. Averaging $A$ along each cyclic diagonal gives the closest circulant matrix in Frobenius norm.

| Constraint or construction | Relative operator error |
|---|---:|
| Best possible circulant map | 98.57% |
| Closest orthogonal map on 32 coordinates | 61.21% |
| Closest orthogonal map with one global scale | 53.23% |
| Programmed neighboring rotations with 32 signed gains | 1.403e-15 |
| Programmed rotations with 32 auxiliary coordinates and one output scale | 1.389e-15 |

The circulant bound applies to the stated symmetry class, including any number of identical linear time steps. A particular nearest-neighbor ring can be more restricted. The bound does not apply to a spatially programmed lattice.

**We also tested a fully norm-preserving signal evolution.** Attach a second real coordinate, initially zero, to each site. At the gain step, rotate each signal coordinate into its own auxiliary by $\arccos(g_i/s)$ where $s=\max_i|g_i|$. The visible signal becomes $g_i x_i/s$. The auxiliary retains the remaining energy and is held fixed during the final rotations. Multiply the visible output by the single scalar $s=1.8$. The largest relative change of total squared norm over the basis inputs and fresh examples was 1.360e-15. This buys exact real-arithmetic realization with hidden coordinates and a global scale. The full input and program must still be supplied.

## An independent exact certificate

The [exact ring](../src/exact_ring.py) provides an arithmetic check that does not depend on SVD or trigonometric accuracy. Finite binary64 weights represent exact rational numbers with power-of-two denominators. We rebuilt the eight-layer teacher with integer numerators, propagated each basis vector exactly, and expressed the combined matrix as $A=N/2^{500}$.

At site $i$ load $x_i$ into a traveling register $u_i$, initialize accumulator $a_i=0$, and load a local tape with entries $P_i[t]=N_{i,(i-t)\bmod n}$. One tick performs

$$
a_i' = a_i + P_i[0]u_i,\qquad
u_i'=u_{(i-1)\bmod n},\qquad
P_i'=\operatorname{shift}(P_i).
$$

After 32 ticks, each input has visited every site exactly once, so $a_i=\sum_j N_{ij}x_j$. The output divides by the shared power of two. Both traveling values and tapes return to their starting positions. A fresh call clears the accumulators.

We saved and reloaded the ring, then checked it against a separate product using exact fractions and the opposite multiplication association.

- **0 of 1,024** operator coefficients disagreed. Equality on a basis proves equality for every real input under the specified linear arithmetic.
- **0 of 2,048** additional outputs disagreed across 64 signed integer inputs.
- The largest numerator needed 500 bits. The exported text file occupies 131,382 bytes. This certificate uses more bytes than the original floating-point weights.

The guarantee concerns the real linear map defined by the stored weights. An ordinary floating-point teacher rounds intermediate products and additions, so its outputs need not match bit for bit. The exact certificate belongs to the arithmetic ring. The oscillator program has an algebraic identity and a numerical check.

## Can we extract the program by observation alone?

We fitted $XA^\top=Y$ by minimum-norm least squares, then compiled the fitted map. One source was a sequence of independent Gaussian input vectors. The other was a **single autonomous trajectory** from one random start, with $x_{t+1}=f(x_t)$. This is an iteration of the trained linear map, with no external tokens or hidden recurrence. The initial training examples and 4,096 final test inputs remained separate.

The final column rounds the recorded inputs and outputs to FP32 only after generating the trace. Fitting and execution then run in FP64. This isolates loss of observation precision from the error of a 32-bit lattice.

| Input source | Pairs | Rank | Condition number | Observed error | Map error | Map error with FP32 traces |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 16 | 16 | Deficient | 3.708e-15 | 6.944e-1 | 6.944e-1 |
| Independent | 32 | 32 | 1.855e+2 | 2.679e-15 | 1.279e-14 | 5.685e-7 |
| Independent | 64 | 32 | 5.045e+0 | 1.979e-15 | 2.185e-15 | 3.777e-8 |
| One trajectory | 16 | 16 | Deficient | 1.676e-15 | 7.184e-1 | 7.184e-1 |
| One trajectory | 32 | 32 | 4.537e+7 | 2.222e-15 | 6.316e-10 | 5.024e-2 |
| One trajectory | 64 | 32 | 4.307e+7 | 2.164e-15 | 3.527e-10 | 4.773e-2 |

Sixteen independent observations gave a near-perfect replay while leaving **69.44% relative error** over the entire map. The data constrain a 16-dimensional subspace. Any change to $A$ that vanishes on that subspace fits the observations equally well.

Thirty-two independent inputs were enough here. The single trajectory also reached full numerical rank, but its condition number exceeded 45 million at 32 steps. Rounding that trajectory to FP32 took its map error to **5.02%**, compared with 5.685e-7 for independent samples. More observations along the same trajectory made little difference. This is one controlled example of why variation in the observed directions matters for extracting a law from a run.

## Teacher training and reproducibility

We used a synthetic regression problem so the full target was known. The target has two independently sampled orthogonal factors and 32 geometrically spaced singular values from 0.2 to 1.8. The teacher saw 1,024 Gaussian input vectors with noiseless targets. We trained all eight linear matrices with full-batch gradient descent at learning rate 0.045 using the input and cross-covariance matrices as sufficient statistics. Training seed was 15001, test seed 15002 and passive observation seed 15003.

The first run started with all eight matrices orthogonal. It retained 6.05% relative task error on fresh inputs after 5,000 steps. Its extracted lattice still reproduced that imperfect teacher to 1.855e-15. We retained the run in the measurements and halved the initial scale of the final layer for the main teacher. It met the training threshold after 900 steps with 6.660e-12 relative error on fresh examples. The fitting error against the synthetic task and the extraction error against the fitted teacher measure different things.

## Run locally

From the study directory, the experiment needs Python and NumPy. It uses the CPU and no downloaded model. The commands regenerate the artifacts in **results/linear_15/**. To write elsewhere, use **--out** on the experiment and **--output** on the viewer.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B -u src/experiment_linear.py
& $py -B src/view_linear.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

Run the exported programs without the teacher or training code.

~~~python
import numpy as np
from pathlib import Path
from linear_lattice import Program, run, conservative
from exact_ring import replay

root = Path("results/linear_15")
x = np.arange(32, dtype=np.float64) - 16
program = Program.load(root / "span8.npz")
y = run(program, x)
y_rot, auxiliary, scale, drift = conservative(program, x)
y_exact = replay(root / "exact_ring.json", x)
np.testing.assert_allclose(y, np.asarray(y_exact, dtype=float), atol=1e-12)
np.testing.assert_allclose(y_rot, y, atol=1e-12)
~~~

## What this establishes

A fixed local rule with model-specific initial conditions can execute a general square linear map. It can reproduce the full input–output behavior without identifying the trained network’s unique internal organization. For example, inserting $S$ after one layer and $S^{-1}$ before the next preserves the overall map for any invertible $S$.

The next controlled test is to insert one known nonlinearity between two linear groups. With access to that boundary, each linear group can still be compiled exactly. With only external observations, recovering where the nonlinear operation acts becomes a new identification problem.
