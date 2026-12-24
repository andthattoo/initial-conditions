# One Machine, Three Programs

[Initial Conditions](../../README.md) · [Experiment index](#experiment-index) · [Run locally](#reproducing-the-experiments) · [Standalone runtime](src/phase_lattice.py)

What would it mean for a model to be the *starting state* of a machine? A simple test is to give the machine a task once, then let it process a stream of images. The program must survive while the images keep changing.

We built a machine that does this for three classification tasks. A program is a file of **960 floating-point numbers**. Loading it sets 480 rotating pairs in motion. Ten ticks later the machine has classified an image. The next image arrives, the rotations continue, and the same sequence of operations runs again.

[Run the offline comparison](src/demo.py) or inspect the three states for [digits](results/phase_27/mnist.state), [clothes](results/phase_27/fashion.state) and [Japanese characters](results/phase_27/kmnist.state).

## Interactive figures

Open these standalone files in a browser after cloning. They run offline.

- [Inside the digit lattice](figures/inside-the-digit-lattice.html) lets you follow a digit through the network, inspect the ring and compare the learned interaction patterns.
- [Where the lattice makes mistakes](figures/shared-lattice-errors.html) shows class accuracy and the most frequent wrong label for each dataset.
- [Five oscillators, one pattern](figures/five-oscillators-one-pattern.html) follows the same interaction through twenty ticks. Switch tasks and compare the reconstructed gain with the original at each step.

## What we measured

Each row uses the official test sets and one view per image. The last column compares individual predictions against the first row across all 30,000 images. The size column counts task data across **all three tasks**, including any shared lookup table and file metadata. It excludes the common runtime and working memory.

| Representation | Program bytes | MNIST | Fashion-MNIST | KMNIST | Changed labels |
|---|---:|---:|---:|---:|---:|
| [Three FP32 gain matrices](results/shared_25/programs.bin) | 11,520 | 99.14% | 86.16% | 87.16% | 0 |
| [Five oscillator pairs per pattern](results/phase_27/standalone.json) | 11,520 | 99.14% | 86.16% | 87.16% | 0 |
| [Lossless gain archive](results/gains_26/archives/exact.bin) | 9,561 | 99.14% | 86.16% | 87.16% | 0 |
| [Shared table of quantized gains](results/gains_26/archives/joint8.bin) | 3,404 | 99.17% | 86.18% | 87.17% | 317 |
| [Five pairs trained from scratch](results/phase_27/fresh/5/metrics.json) | 11,520 | 99.14% | 86.41% | 86.97% | 2,323 |
| [Four pairs trained from scratch](results/phase_27/fresh/4/metrics.json) | 9,216 | 98.98% | 84.83% | 85.36% | 2,542 |

The most instructive comparison is between the first and fourth rows. Quantization improved the number correct by just three, two and one images respectively. Those small net changes conceal **317 changed predictions**. An accuracy table alone cannot tell us whether we preserved the computation.

## How we got here

### 1. Recover a function from observations

We started with networks small enough to check algebraically. A linear network can be recovered by measuring where the coordinate basis goes. With ReLUs, each activation pattern defines a different linear map. A change of slope along a line gives evidence for an activation boundary. Deeper layers hide some boundaries, so later probes target regions the earlier ones missed.

The strongest warning came in [Experiment 19](reports/EXPERIMENT_19.md). Two incomplete reconstructions agreed with their teachers on 4,096 random inputs each. Targeted probes then exposed their mistakes. In [Experiment 20](reports/EXPERIMENT_20.md), a second four-layer network lacked a region required by the original algorithm. The fallback left one direction unresolved. The reports distinguish the observed transcript from the independent proof using the teacher.

For [MNIST](reports/EXPERIMENT_21.md) we trained a bias-free network with 784 inputs, four hidden layers of 32 ReLUs and ten output scores. The extractor used **100,967 exact vector queries**, including repeats, with unrestricted synthetic inputs outside the pixel range. A separate verification established equality of the exact ring and the trained function on every real input. The original model and its reconstruction both missed 293 test digits.

This teacher had 28,480 weights. Its floating-point oscillator implementation also had 28,480 coefficients. The exact recovery gave us a reference function to study. It saved no parameters.

### 2. Ask which structure can be shared

[Experiment 22](reports/EXPERIMENT_22.md) packed the MNIST program into 40,206 bytes and kept the 10,000 test decisions. [Experiment 23](reports/EXPERIMENT_23.md) went further by generating many interactions from shared patterns. The first version learned the patterns too. Its compact follow-up averaged 97.47% over five fits with 5,920 fitted numbers.

In [Experiment 24](reports/EXPERIMENT_24.md), we fixed the patterns before training. Let $V^\top$ read a local signal into 96 components and let $U$ write those components back. Both are fixed $32 \times 96$ matrices. Only the strength of each component varies with stage $t$.

$$
y_t = U\,\mathrm{diag}(G_{t,:})\,V^\top x_t
    = \sum_{r=1}^{96} U_{:r} G_{tr} (V_{:r}^\top x_t).
$$

Ten stages give $10 \times 96 = 960$ learned scalars. Each stage reuses its map across locations. The two fixed matrices contribute 6,144 entries generated from signed, permuted Hadamard patterns with seed 24001. The circuit also specifies how to center images, extract patches, shift channels, apply nonlinearities, pool and read out ten scores.

**The graph mattered.** With fixed, data-independent patterns the earlier flat graph scored 94.36% on MNIST. The spatial version reached 99.14% in one view. It uses 29.7 times fewer trained scalars than the original dense classifier and does more arithmetic per image. The spatial model was trained separately. The basis, augmentation and training schedule also varied across the comparison. The exact extraction proof applies to the original network.

[Experiment 25](reports/EXPERIMENT_25.md) fixed this same spatial circuit for all three tasks. We fitted one matrix $G$ per dataset. [Experiment 26](reports/EXPERIMENT_26.md) found that a shared vocabulary of 256 scalar values worked well. Tying corresponding locations across tasks hurt at least one task at every positive sharing level tested. The evidence supports sharing the available values more strongly than sharing their placement.

### 3. Turn a table into motion

For one pattern $r$, the ten entries down its column are ten samples of a signal. [Experiment 27](reports/EXPERIMENT_27.md) encodes them as five planar oscillators with angles $18°,54°,90°,126°,162°$ per tick. The five starting positions and five quadrature coordinates contain the same ten real numbers in a different basis.

At each tick the current oscillator positions control how strongly that pattern contributes to the image. After ten ticks all positions and quadrature coordinates have changed sign. A one-bit clock flips the sign of the input to the interaction, so the next image sees the same sequence of effective maps. After twenty ticks the oscillators return to their starting state in exact arithmetic.

This Fourier construction works on the **ten-stage program**. The spatial routing, nonlinearities and readout still run. The oscillators evolve independently of the pixels, and their interaction with the image field is fixed. Freezing the motion reduced the three scores to 9.35%, 9.37% and 12.72%. The order in which the circuit applies its interactions matters.

The [continuous test](results/phase_27/metrics.json) initialized each task once and ran 10,000 images sequentially, or 100,000 ticks. Both FP32 and FP64 reproduced every reference decision. Floating-point scores differed slightly. The [standalone audit](results/phase_27/standalone.json) also ran the image classifier in isolation without the compiler or gain files.

Directly training the initial state is a separate experiment. It used only labels and the fixed machine. Dropping one pair per pattern reduced the task program from 960 to 768 values, and all three scores fell. We have one such fit per size and task. More seeds would help separate the effect of program size from training variation.

## Experiment index

The original experiment identifiers match the scripts and result directories. Each report documents its procedure, controls, measurements and limits. Open the HTML files locally after cloning to use the interactive figures.

| Report | Question | Evidence |
|---|---|---|
| [15 · Linear networks](reports/EXPERIMENT_15.md) | Can local rotations execute an eight-layer linear map? | [Operator comparison](results/linear_15/index.html) |
| [16 · One ReLU layer](reports/EXPERIMENT_16.md) | Which boundaries expose hidden units? | [Probe viewer](results/relu_16/index.html) |
| [17 · Two ReLU layers](reports/EXPERIMENT_17.md) | Can we recover connections between hidden units? | [Recovery viewer](results/relu_17/index.html) |
| [18 · Three ReLU layers](reports/EXPERIMENT_18.md) | Can an unobservable weight be safely omitted? | [Recursive extraction](results/relu_18/index.html) |
| [19 · Adaptive probes](reports/EXPERIMENT_19.md) | Where do random probes miss disagreements? | [Two recoveries](results/relu_19/index.html) |
| [20 · Four ReLU layers](reports/EXPERIMENT_20.md) | Which geometric assumptions break on replication? | [Recovery](results/relu_20/index.html) and [unresolved case](results/relu_20/masked.json) |
| [21 · MNIST extraction](reports/EXPERIMENT_21.md) | Can the exact ring recover a trained digit classifier? | [Digit gallery](results/mnist_21/index.html) |
| [22 · Packing](reports/EXPERIMENT_22.md) | Which coefficient bits affect the decisions? | [Size and error](results/mnist_22/index.html) |
| [23 · Frequency representation](reports/EXPERIMENT_23.md) | Can shared patterns generate the interactions? | [Pattern explorer](results/mnist_23/index.html) |
| [24 · Fixed factors](reports/EXPERIMENT_24.md) | How far can 960 learned gains go? | [All scores](results/mnist_24/metrics.json) |
| [25 · Task switching](reports/EXPERIMENT_25.md) | Can the same graph serve three datasets? | [Checkpoints and scores](results/shared_25/metrics.json) |
| [26 · Joint compression](reports/EXPERIMENT_26.md) | Do the tasks share values, locations or both? | [Archive comparison](results/gains_26/metrics.json) |
| [27 · Initial conditions](reports/EXPERIMENT_27.md) | Can a fixed rule execute the program from state alone? | [Stream results](results/phase_27/metrics.json) |

## Reproducing the experiments

Follow the [environment setup](../../README.md#run-locally) with the [pinned packages](requirements.txt). Run all study commands from `studies/oscillator-programs`. The scripts live in [src](src/), with their [tests](src/tests/) in a separate folder. The PowerShell blocks in the early reports use `$py = 'python'` in the activated environment. The reference environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.16.3 and PyTorch 2.8.0 with CUDA 12.8. Some training scripts use CUDA graphs. Use a CUDA-enabled PyTorch build for those runs. Floating-point replay can depend on the numerical libraries and hardware.

### Without downloading data

```sh
python src/demo.py
python -m unittest discover -s src -p "test_*.py"
```

The [demo](src/demo.py) sends a rectangular outline and a vertical stroke through both implementations, one image at a time in the oscillator runtime. It checks all six pairs of predicted class indices. These images have no ground-truth labels. For a separate, exact extraction check, run `python src/verify_mnist.py` against the saved transcript as described in [Experiment 21](reports/EXPERIMENT_21.md).

### With the official datasets

```sh
python src/mnist_teacher.py --download-only
python src/shared_data.py --download
```

These commands fetch missing archives and verify checksums. The archives go under the ignored `runs/` directory. The [digit gallery](results/mnist_21/index.html) includes 60 MNIST examples and the [prediction archive](results/mnist_21/test_predictions.npz) includes test labels. The complete image datasets are separate downloads.

To reproduce the last study using the existing gain bundle, follow [the full evaluation procedure](reports/EXPERIMENT_27.md#reproduction-and-isolation-checks). Many evaluation and training scripts write to the saved paths under `results/`. Use a separate working copy if you want to compare regenerated files with the originals. In particular, `mnist_teacher.py --download` also trains the teacher.

### Run your own inputs

Store light-on-dark 28 × 28 images as a NumPy uint8 array of shape `(N, 28, 28)`. Inference needs NumPy, PyTorch, [phase_lattice.py](src/phase_lattice.py) and the desired state file.

```sh
python src/phase_lattice.py results/phase_27/mnist.state images.npy --batch 1
```

The output is one predicted class index per image. Replace the filename with `fashion.state` or `kmnist.state` to change programs. See the [label order](src/switch_g.py) for each task.
