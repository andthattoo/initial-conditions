# Experiment 21 · Extracting a four-layer MNIST classifier

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_20.md) · [Next](EXPERIMENT_22.md)

**The 32-site ring exactly implements the trained classifier for every real input.** An independent check of the exported program matched all 128 hidden units and all five weight matrices up to neuron order and positive scale. The ring reproduced the ten scores for each of the 10,000 test digits, including all 293 mistakes.

[Explore the digits and logits](../results/mnist_21/index.html) · [Measurements](../results/mnist_21/metrics.json) · [Probe history](../results/mnist_21/scan.json) · [Training curve](../results/mnist_21/training.json)

Two constraints matter. The extractor used **exact score vectors and unrestricted synthetic inputs**. Every probe was outside the normal pixel range. Also, the floating-point oscillator stores 28,480 angles and gains, equal to the original weight count. The experiment demonstrates a change in how the function is executed. Parameter compression remains open.

## What changed

[Experiment 20](EXPERIMENT_20.md) used 32 input and 32 output coordinates. Here we trained on the original digit labels, kept four hidden layers of 32 ReLUs each and changed both ends to accommodate MNIST. With $\rho(t)=\max(0,t)$ acting coordinatewise, the network is

$$
f(x)=E\,\rho(D\,\rho(C\,\rho(B\,\rho(Ax)))).
$$

There are 784 input coordinates, three square hidden-to-hidden matrices and ten output logits. There are no biases. The readout $E$ has shape $10\times32$. Even if we knew it, its outputs could not uniquely determine 32 arbitrary activations by matrix inversion. The extraction therefore uses how the scores **change** when one hidden unit switches on or off.

### Training

- The [Keras MNIST archive](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py) supplied 60,000 training examples and 10,000 test examples. The loader checks its SHA-256 digest. The archive stays in the ignored runs directory.
- Each flattened image uses pixel values divided by 256. This keeps every input exactly representable in binary. Labels enter the softmax cross-entropy loss. The probe interface returns the ten raw scores before softmax.
- [Training code](../src/mnist_teacher.py) uses NumPy FP64, orthogonal initialization, seed 21001, shuffled batches of 256 and Adam with $\beta_1=0.9$, $\beta_2=0.999$. Cosine decay takes the learning rate from approximately 0.002 to 0.0001 over 4,700 updates.
- We kept the final checkpoint at 20 epochs. It reached 99.2333% training accuracy and **97.07% test accuracy**. No lattice was trained on digit labels.

## What the extractor could observe

The extractor knows the dimensions, ReLU gates and absence of biases. It can choose signed inputs and request exact logits. It has no image examples, labels, hidden activations, gradients or weights. [The private score service](../src/observe_mnist.py) evaluates the stored binary weights as exact rational numbers. Inputs lie on a $2^{-30}$ grid. Each logit is recorded as an integer over a common denominator of $2^{351}$. This is a powerful observation model.

The [transcript](../results/mnist_21/observations.json.gz) holds 100,967 calls, including repeated calls, with 99,476 distinct input specifications. Each input specifies 32 fixed pixel positions plus at most one extra coordinate. All other entries are zero. No query lay in $[0,1]^{784}$. The largest absolute coordinate was 2,447.04. A conventional digit-classification API that returns only a label would omit nearly all of this information.

[Isolated replay](../src/verify_mnist.py) copied the compiler files and the transcript into a fresh temporary directory. It contained no teacher code, checkpoint or MNIST files. The policy regenerated each requested input in sequence and rejected unused or mismatched records. It reproduced the scan, the entire rational program and every floating-point oscillator parameter.

| Phase | Additional calls | Running total |
|---|---:|---:|
| Find the first two layers on 32 coordinates | 18,825 | 18,825 |
| Recover the third map and find 28 output directions | 33,714 | 52,539 |
| Search for more fourth-layer switches | 13,382 | 65,921 |
| Measure isolated slope changes | 8,448 | 74,369 |
| Orient 31 rows and complete 71 coefficients | 2,068 | 76,437 |
| Discover and identify the remaining unit | 434 | 76,871 |
| Extend the first map to all 784 pixels | 24,096 | **100,967** |

This counts the final reproducible extraction. Development trials and private verification are separate. During development, an attempted certificate for a provisional 31-unit solution failed. The final policy searches for a residual whenever one unit is missing. It uses no private counterexample or teacher parameters to choose its probes.

## Recovery

### 1. Restrict the input, then recover the first three maps

A fixed permutation with seed 21002 selects 32 pixels before any response is observed. Let $A_S$ be those columns of $A$. For this teacher they give an invertible matrix. On a chord through input space, a changing ReLU mask produces a kink in the piecewise-linear score vector. Recurrent input normals across different chords locate first-layer switches. Repeating inside the cone $A_S x>0$ recovers $G=B A_S$ and then $B$.

[The switch scan](../src/mnist_switches.py) reuses the earlier adaptive method. It distinguishes candidate depths using the bit lengths of primitive integer score changes, a heuristic specific to this observation format. It merges partial third-layer normals across different second-layer masks. One last refinement increased third-layer coverage from 1,023 to 1,024 coefficients. The later exact audit independently checks these choices.

### 2. Separate 32 hidden units through ten scores

Let $v=\rho(C\rho(Gx))$ in this cone. Write $e_i$ for an output column normalized by its largest absolute entry, absorbing the positive scale into row $d_i$ of the fourth map. If only gate $i$ changes between two nearby linear regions, the difference between their input Jacobians satisfies

$$
\Delta J=\pm e_i d_i M_3 C M_2 G ,
$$

where $M_2,M_3$ are the unchanged diagonal gate masks. The centered chord gap is a positive multiple of $e_i$. This groups repeated observations of a switch even when the 32 columns of $E$ are linearly dependent.

[The jump solver](../src/mnist_jumps.py) measures slopes by querying both sides in each of 32 coordinate directions. It checks the rank-one relationship exactly, removes $G$ on the right, and solves for exposed entries of $d_i$. Overlapping entries align the signs across regions. This recovered **921 of 992 coefficients** for 31 visible units, up to a sign per row.

### 3. Use a numerical estimate to choose exact equations

For a row representative $\tilde d_i$ with unknown orientation $s_i\in\{-1,1\}$, the identity $2\rho(t)=|t|+t$ gives, wherever the residual unit is silent,

$$
2 f(x)-\sum_i e_i|\tilde d_i v|=\sum_i s_i e_i(\tilde d_i v).
$$

[The completion step](../src/mnist_tail.py) temporarily fills holes with zero and fits the signs on 1,500 probes. The largest deviation of a fitted coefficient from unit magnitude was approximately 0.01464. Another 568 probes aimed to activate each missing source and destination together.

A damped Gauss–Newton fit over the 71 unknown entries took 17 accepted updates to estimate the masks. For fixed masks the unknown coefficients occur linearly. The design column for $D_{ij}$ at a sample is $e_i\,1_{d_i v>0}\,v_j$. Pivoted QR selected 71 independent scalar observations. Fraction-free elimination solved those equations exactly. The approximate fit controls equation selection only.

### 4. Find the rare final unit

Subtracting all 31 recovered contributions leaves

$$
r(x)=f(x)-\sum_{i=1}^{31}e_i\,\rho(d_i v)=e_{32}\,\rho(d_{32}v).
$$

[Residual search](../src/mnist_residual.py) concentrates activity on different third-layer coordinates. Only **4 of 320** such probes had nonzero residual. All four pointed along the same output direction. This is a rate for a deliberately selected set of probes, with no implication for ordinary MNIST images.

| Additional measurements | Cumulative probes in this stage | Independent equations for the last row |
|---|---:|---:|
| Third-layer pulses | 320 | 4 |
| Local perturbations | 388 | 21 |
| Targeted coactivation | 434 | 32 |

The last 32 independent equations determine the row exactly. A unit missed by the first 31-direction scan can therefore be necessary to the full function.

### 5. Restore the remaining pixels

[The input extension](../src/mnist_queries.py) chooses a base point where just first-layer unit $i$ is active. The entire downstream computation is then a constant output vector times one scalar. For any nonzero baseline score $f_k(x)$ and a sufficiently small change to pixel $j$ that preserves this mask,

$$
A_{ij}=\frac{(A_Sx)_i}{\delta}\left(\frac{f_k(x+\delta u_j)}{f_k(x)}-1\right).
$$

Here $u_j$ is a coordinate unit vector. We used $\delta=1/256$ and checked score-vector collinearity exactly. Each of 32 rows required one baseline and 752 additional measurements.

## The two lattice programs

[The runtime](../src/mnist_lattice.py) streams 784 pixels through 32 sites in 25 blocks, padding the last block with 16 zeros. First-layer accumulators persist until every block has passed. Applying ReLU separately to each input block would change the function.

**Exact ring.** Each site receives a value from its neighbor and adds a clock-indexed multiple to its accumulator. During a block starting at offset $b$, tick $t$ delivers the input at $b+((i-t)\bmod 32)$ to site $i$. The 32 ticks visit every coordinate once. The tape provides the matching row coefficient. Positive rational scales pass through ReLU and are absorbed into the next stage. Four more blocks execute the three hidden maps and the readout. The complete period is $(25+4)\times32=928$ ticks.

**Floating-point oscillator.** Every input block, hidden map and readout is factored into adjacent rotations and signed gains. The oscillator runs 3,455 ticks per image. It uses 28,480 real numbers, exactly the dense count $784\times32+3\times32^2+10\times32$. The [oscillator file](../results/mnist_21/oscillator.npz) is 228,394 bytes. The [exact ring](../results/mnist_21/exact_ring.json) is 555,114 bytes as JSON. The [teacher checkpoint](../results/mnist_21/teacher.npz) is 229,032 bytes. File format overhead accounts for the small difference between the two FP64 files. No speedup is claimed.

## How we established equality

[The evaluator](../src/evaluate_mnist.py) reloaded the exported tapes, reconstructed their rational maps and only then compared them to the checkpoint. Each recovered hidden layer admits a permutation and a positive diagonal rescaling. Write their product as $S_\ell$. The check verified the following identities exactly, with zero omissions or substituted coefficients.

$$
\hat A=S_1 A,\quad \hat B=S_2 B S_1^{-1},\quad
\hat C=S_3 C S_2^{-1},\quad \hat D=S_4 D S_3^{-1},\quad
\hat E=E S_4^{-1}.
$$

Since $\rho(S_\ell z)=S_\ell\rho(z)$, induction shows that corresponding hidden states agree up to $S_\ell$ after each complete stage. The last map cancels the last transformation. This proves equality for all real inputs under exact arithmetic, including at gate boundaries. It does not imply equality of individual oscillator ticks with DNN layers or bitwise agreement with rounded hardware operations.

| Execution | Correct out of 10,000 | Class changes vs exact teacher | Relative logit error |
|---|---:|---:|---:|
| Exact teacher | 9,707 | 0 | 0 |
| Rational ring | 9,707 | 0 | 0 |
| FP64 oscillator | 9,707 | 0 | $5.46\times10^{-15}$ |
| FP32 oscillator | 9,707 | 0 | $9.07\times10^{-7}$ |

All 100,000 test scores were compared using integer numerators and their common denominators. A separate scalar implementation checked 18 signed or special inputs and four images for another 220 exact comparisons. The [prediction archive](../results/mnist_21/test_predictions.npz) contains labels, predictions and rounded scores for display.

The smallest test gap between the two leading teacher scores was 0.008203. Even twice the maximum FP32 score error, $2\times5.1515\times10^{-5}$, was below that gap. Ordinary dense FP64 inference also made zero class changes and differed from the rounded exact scores by at most $2.76\times10^{-14}$.

## Reproduction

We used Python 3.12, NumPy 2.3.5 and SciPy 1.16.3 on CPU. From the study directory, the saved transcript can be replayed without the dataset or private teacher.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_mnist.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

To retrain, record a fresh transcript and rebuild the evaluation and viewer, use the commands below. This regenerates files under the results directory. Numerical library differences may affect training, search and the adaptive path. The current identification policy assumes the observed pattern of 31 switch directions followed by one residual direction or full coverage at the switch stage. Other checkpoints may need a different search.

~~~powershell
& $py -B src/mnist_teacher.py --download
& $py -B src/observe_mnist.py
& $py -B src/verify_mnist.py
& $py -B src/evaluate_mnist.py
& $py -B src/view_mnist.py
~~~

To run both compiled programs on a new image without the teacher, pass a 28 by 28 array of raw unsigned pixels to the function below.

~~~python
from fractions import Fraction
from pathlib import Path
import numpy as np
from mnist_lattice import ExactProgram, Program, run

root = Path("results/mnist_21")
ring = ExactProgram.load(root / "exact_ring.json")
oscillator = Program.load(root / "oscillator.npz")

def predict(pixels):
    x = np.asarray(pixels, dtype=np.uint8).reshape(784)
    exact = ring.run([Fraction(int(p), 256) for p in x])
    approx = run(oscillator, x / 256, dtype=np.float32)
    return int(np.argmax(exact)), int(np.argmax(approx))
~~~

## What this tells us

One classifier trained on real labels retained enough observable structure for exact extraction despite its narrow readout. Local slope changes and the residual of an incomplete model exposed computations that the first scan missed. The method still relies on positive homogeneity, a known architecture, controllable inputs and high-precision outputs. To test how much these observations matter, the next controlled experiment could keep the checkpoint fixed and round the score interface to FP64 while leaving the probes unrestricted.
