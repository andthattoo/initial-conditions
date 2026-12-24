# Experiment 27 · A program in the initial state of a lattice

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_26.md)

**One fixed oscillator circuit reproduced all 30,000 original test decisions.** Each task starts with a different set of 480 oscillator positions and 480 quadrature coordinates. After initialization the circuit needs only the current oscillator state, a one-bit clock, the next image and task-independent rules. It never loads a gain matrix or constructs a task-specific interaction matrix during inference.

[Standalone runtime](../src/phase_lattice.py) · [Continuous-stream results](../results/phase_27/metrics.json) · [Standalone replay](../results/phase_27/standalone.json) · [Offline compiler](../src/compile_phase.py)

## What was eliminated?

The [earlier classifier](EXPERIMENT_25.md) used ten persistent rows of gains to program ten successive maps. This experiment eliminates that table from the inference implementation. The exact construction is a reversible change of coordinates in real arithmetic. Each of the 96 original patterns still requires ten real numbers of program information. The FP32 initial state occupies **3,840 bytes per task**, exactly the size of the original FP32 gains.

The oscillator dynamics are linear and independent of image content. A fixed nonlinear interaction couples them to the image field. The system retains a fixed schedule of patch extraction, spatial routing, pooling and readout. A fixed ten-step loop marks the stages of that schedule. There is no claim that the system discovered its own topology, learned new tasks without examples, or used fewer operations.

## Results on the three official test sets

| Task | Original | Compiled initial state | Changed decisions | Oscillators frozen | Highest band removed |
|---|---:|---:|---:|---:|---:|
| [MNIST](../results/phase_27/mnist.state) | 99.14% | **99.14%** | 0 | 9.35% | 14.48% |
| [Fashion-MNIST](../results/phase_27/fashion.state) | 86.16% | **86.16%** | 0 | 9.37% | 15.85% |
| [KMNIST](../results/phase_27/kmnist.state) | 87.16% | **87.16%** | 0 | 12.72% | 11.25% |

Each primary run processed 10,000 images sequentially with one view each. The program was loaded once per task. The image field was replaced on each frame and no program reset occurred in the measured sequence. Each test image took ten oscillator ticks. Over 100,000 ticks per task the 64-bit implementation had relative state drift below $10^{-11}$. The 32-bit stream had drift below $2.6\times10^{-6}$ and also matched every original decision.

The largest absolute score discrepancy against the FP32 reference was below $7.6\times10^{-5}$ for the FP64 stream and $3.4\times10^{-4}$ for the FP32 stream. Scores are not bitwise identical. The equality proof below is over the reals. Numerical agreement is an observation about the tested sequences.

Freezing repeats the first interaction pattern configuration at all ten stages. Removing the highest band sets its initial coordinates to zero without retraining. These controls demonstrate the importance of the programmed trajectory in this implementation. Other sequencing mechanisms could realize the same ten maps.

## Derivation

Let $r$ index a source and destination pattern, and $t=0,\ldots,9$ index the ten operations. The old linear action on a local patch, a shifted site or the pooled readout was

$$
q_r = V_{:r}^\top x,\qquad y_i = \sum_r U_{ir}G_{tr}q_r.
$$

Use the appropriate first 25 input components for the patch, all 32 for the hidden maps and the first ten output components for the readout. The same signed Hadamard banks $U,V$ appear in every task.

### Encode ten samples as five oscillators

Use the five angles $\theta_k=(2k+1)\pi/10$ for $k=0,\ldots,4$. These are rotations by 18°, 54°, 90°, 126° and 162° per tick. The compiler computes

$$
z_{kr}(0)=\frac{1}{5}\sum_{s=0}^9 G_{sr}\exp(-\mathrm{i}s\theta_k).
$$

The runtime stores real coordinate pairs $z=a+\mathrm{i}b$. After each interaction a fixed two-dimensional rotation advances every pair.

$$
\begin{pmatrix}a'\\ b'\end{pmatrix}
=
\begin{pmatrix}\cos\theta_k&-\sin\theta_k\\ \sin\theta_k&\cos\theta_k\end{pmatrix}
\begin{pmatrix}a\\ b\end{pmatrix}.
$$

Sampling the real coordinate before the update gives $\sum_k a_{kr}(t)=G_{tr}$ on the first ten ticks. To see why, substitute the compiler into the rotation law. The coefficient on the source sample at time $s$ is

$$
\frac{1}{5}\sum_{k=0}^4\cos((t-s)\theta_k)
=\frac{1}{10}\sum_{k=0}^9\exp(\mathrm{i}(t-s)(2k+1)\pi/10)
=\delta_{ts}.
$$

The middle expression pairs conjugate frequencies. Its sum vanishes at every nonzero integer difference of magnitude below ten by the geometric series identity. This is a finite Fourier change of basis on the ten-step program. The activations and other nonlinear image operations are carried through unchanged.

### Apply the program without rebuilding a row

The fixed mixer uses only addition, subtraction and squaring. For a local signal $q$ and position $a$ it computes

$$
P(a,q)=32\left[(a+q/128)^2-(a-q/128)^2\right]=a q.
$$

The implementation applies $P$ separately at every oscillator before adding their contributions. For each stage it computes $y_i=\sum_r U_{ir}\sum_k P(a_{kr}(t), p q_r)$, where $p$ is the reference sign. No operation needs a 10 × 96 gain tensor, a sampled gain row or a learned weight matrix. Algebraically the output still has the same effective gain. The fixed scaling balances operand magnitudes in finite precision.

After ten steps all five pairs have rotated by odd multiples of $\pi$, so the program state has changed sign. After twenty it returns. A single bit $p$, initialized to $+1$ and negated after each image, cancels the opposite sign on alternating frames. Thus the same classification law repeats without restoring the initial coordinates. The per-stage linear actions match, and applying the same deterministic nonlinear operations gives equality of the whole classifier by induction.

## Learning states directly from labels

The [direct trainer](../src/train_phase.py) starts from random oscillator states and sees class labels only. No source gains, teacher targets or compiled initial states enter its optimizer. We trained four-pair states and a five-pair control with the same seed, data split, augmentation and 17,500-step schedule. Four pairs exclude the 162° frequency. The smaller model uses 768 initial values, a 20% reduction. The original source networks and the new five-pair models have the same theoretical function class, but their optimization paths differ.

| Training from scratch | MNIST | Fashion-MNIST | KMNIST | Changed decisions vs original |
|---|---:|---:|---:|---:|
| [Four pairs, 768 values](../results/phase_27/fresh/4/metrics.json) | 98.98% | 84.83% | 85.36% | 2,542 |
| [Five pairs, 960 values](../results/phase_27/fresh/5/metrics.json) | 99.14% | 86.41% | 86.97% | 2,323 |

The fresh five-pair model tied the original MNIST count, added 25 correct Fashion-MNIST predictions and lost 19 correct KMNIST predictions. Only the compiled full-size program matched every original decision on all three tasks.

Each row below links to the fresh initial states. These are new fits, so equal aggregate scores would not imply identical decisions.

| Task | 768 initial values | 960 initial values |
|---|---|---|
| MNIST | [Four pairs](../results/phase_27/fresh/4/mnist.state) | [Five pairs](../results/phase_27/fresh/5/mnist.state) |
| Fashion-MNIST | [Four pairs](../results/phase_27/fresh/4/fashion.state) | [Five pairs](../results/phase_27/fresh/5/fashion.state) |
| KMNIST | [Four pairs](../results/phase_27/fresh/4/kmnist.state) | [Five pairs](../results/phase_27/fresh/5/kmnist.state) |

For training speed the code probes the mixer on the 32 standard input vectors and builds temporary convolution operators for that batch. The sole optimized tensor is the initial state. The [gradient tests](../src/tests/test_stream_phase.py) compare this accelerated path with direct field evolution. Evaluation uses the same direct oscillator runtime as the compiled states. Only one seed per size was tested, so the gap cannot be attributed to dimension alone.

## Does the older compression still work?

The order of operations matters. We tested the previous shared table in two different ways.

| Single-view standalone run | MNIST | Fashion-MNIST | KMNIST |
|---|---:|---:|---:|
| Compile the three original programs | 99.14% | 86.16% | 87.16% |
| Compile the [3,404-byte gain archive](../results/gains_26/archives/joint8.bin) offline | 99.17% | 86.18% | 87.17% |
| Compress the oscillator states themselves to [3,404 bytes](../results/phase_27/states8.phs) | 99.11% | 86.23% | 87.01% |

The middle row reproduced all 30,000 decisions of the [previously compressed model](EXPERIMENT_26.md). Its three exported FP32 oscillator states together occupy 11,520 bytes. The earlier compressed file encodes gains and is needed only for offline conversion. In the last row, the stored file contains a table of 256 FP16 oscillator coordinates and three 960-byte index grids, plus header and checksum. It is a directly loadable compressed initial-state representation. It fell short of the full baseline on MNIST and KMNIST. No search over quantization settings was performed.

## Reproduction and isolation checks

[Stream evaluation](../src/evaluate_phase.py) compares test logits to the Experiment 25 reference, with TF32 disabled. [Continuous replay](../src/stream_phase.py) uses a CUDA graph that takes a single image, updates the program in place, flips the sign and emits scores. Kernel warm-up happens before the measured sequence. A plain CPU loop is available. The [standalone audit](../src/audit_phase.py) starts Python with isolated imports in a temporary working directory containing the runtime, a state payload and unlabeled images. It evaluates batches of 128 and compares their decisions in the parent process. The fresh processes do not import the compiler, the training code or any baseline model.

Use the environment and local data from [Experiment 25](EXPERIMENT_25.md). For recompilation and reproduction of the primary tests, run the following from the study directory.

~~~sh
python src/compile_phase.py
python src/evaluate_phase.py
python src/pack_phase.py
python src/audit_phase.py
python -m unittest discover -s src -p "test_*.py"
~~~

The two direct fits are optional. The commands below regenerate their checkpoints and use validation count, then cross-entropy, to select each state. Numerical results can vary slightly across GPU runs.

~~~sh
python src/train_phase.py --pairs 4
python src/evaluate_phase.py --fresh --pairs 4
python src/train_phase.py --pairs 5
python src/evaluate_phase.py --fresh --pairs 5
~~~

For inference alone copy [phase_lattice.py](../src/phase_lattice.py) and a state file. Use NumPy and PyTorch. The image file is a uint8 array shaped `(N,28,28)` with a light foreground. The runtime defaults to FP64. Use `--batch 1` for one image per ten ticks. For a larger batch all images in the batch see the same orbit and advance the clock together. The compressed table has slots 0, 1 and 2 in MNIST, Fashion-MNIST and KMNIST order.

~~~sh
python src/phase_lattice.py results/phase_27/mnist.state images.npy --batch 1
python src/phase_lattice.py results/phase_27/from_joint8/fashion.state clothes.npy
python src/phase_lattice.py results/phase_27/fresh/4/kmnist.state characters.npy --pairs 4
python src/phase_lattice.py results/phase_27/states8.phs clothes.npy --slot 1 --float32
~~~
