# A fixed local rule for MNIST

[Initial Conditions](../../README.md) · Experiment 28 · [Results](#results) · [The rule](#the-local-rule) · [Controls](#controls) · [Run locally](#run-locally)

**Can a lattice classify digits if we train only its starting state?** The selected model classified **9,710 of 10,000** official MNIST test images correctly. A smaller version with 784 learned values classified **9,113** correctly.

Each site updates itself from its own state and its eight neighbors. We read ten values at the center. For the selected model, accuracy was 8.83% at tick 10, **97.10% at tick 11** and 12.42% at tick 12. The answer was available at a precise time.

In the [previous study](../oscillator-programs/reports/EXPERIMENT_27.md), the oscillators evolved independently of the image. Here each image starts a fresh trajectory. The pixels and learned values enter the same field and influence one another from the first update. Every tick uses the same fixed rule.

## Results

All scores use one view of each test image. Each run has one frozen kernel shared by the entire grid and all ticks. The grid, channel count, kernel gain and readout time are design choices, selected using validation data.

| Starting state | Grid | Channels per site | Ticks | Learned values | Test accuracy |
|---|---:|---:|---:|---:|---:|
| [Selected overall](results/validation/fine64/initial.f32) | 14 × 14 | 64 | 11 | 11,760 | **97.10%** |
| [Selected under 1,000 values](results/validation/compact12/initial.f32) | 7 × 7 | 64 | 12 | 784 | **91.13%** |
| [One pixel at each site](results/validation/pixel/initial.f32) | 28 × 28 | 16 | 14 | 11,760 | **94.76%** |
| [One pixel and one learned value at each site](results/validation/pixel784/initial.f32) | 28 × 28 | 16 | 14 | 784 | 70.69% |
| [Matched rule, 28 learned channels](results/validation/fine/initial.f32) | 14 × 14 | 32 | 10 | 5,488 | 94.44% |
| [Matched rule, 4 learned channels](results/validation/fine784/initial.f32) | 14 × 14 | 32 | 10 | 784 | 85.17% |

The last two rows use the same frozen kernel, image representation, training schedule, number of ticks and readout. Restricting which channels can be initialized with learned values cost 9.27 percentage points in this pair. The two 28 × 28 models also share their kernel, but their optimization schedules differ.

### Repeats with different random seeds

| Frozen rule seed / initialization and sampling seed | 11,760 values | 784 values |
|---|---:|---:|
| 28001 / 28101, used during selection | 97.10% | 91.13% |
| 28002 / 28102 | 96.69% | 90.26% |
| 28003 / 28103 | 97.32% | 91.20% |
| Mean ± sample SD in percentage points | **97.04 ± 0.32** | **90.86 ± 0.52** |

For each size, we kept the selected configuration and repeated training twice with fresh random kernels, initial fields and minibatches. Each kernel stayed fixed throughout its run. These three runs share a data split, and the first contributed to model selection. We report that first run as the primary result. [Full evaluation records](results/metrics.json)

## The local rule

For a tile width $b$ in $\{1,2,4\}$, arrange the image on an $n \times n$ torus where $n=28/b$. Each cell has $C$ channels. Its first $b^2$ coordinates are the tile's raw pixels in row-major order multiplied by $2/255$. Its last $m$ coordinates come from the **same learned field $P$ for every digit**. Unused coordinates are zero. Tiling is a lossless permutation. The one-pixel runs skip tiling entirely.

The [implementation](src/lattice.py) applies this update at every site $i$ and every tick.

$$
h_i^{t+1}=\tanh\left(\sum_{\delta\in\{-1,0,1\}^2}
K_\delta h^t_{i+\delta \bmod n}\right).
$$

Each $K_\delta$ is a fixed $C\times C$ matrix. Draw entries from a standard normal with NumPy's seeded generator, scale by $g/\sqrt{9C}$ and store as FP32. We use circular padding and PyTorch's cross-correlation convention. There is no bias. The update receives only the current field. The learned tensor has shape $m\times n\times n$, with no time axis. The first update already changes the originally programmed channels in an image-dependent way.

At tick $T$ read the first ten channels at site $(\lfloor n/2\rfloor,\lfloor n/2\rfloor)$ and multiply by five for the cross-entropy logits. This constant has no effect on the predicted class. No learned readout or averaging over other sites is needed.

**What is homogeneous?** The transition is identical at all positions and times. The initialization is spatially patterned, and the measurement selects a particular site and time. Translating the entire initial field translates the trajectory. Translating the image alone leaves $P$ fixed, so the classifier need not be translation invariant. The random matrices distinguish directions and channels.

**What is learned?** In the primary run $P$ holds $60\times14\times14=11{,}760$ values, or 47,040 bytes as raw FP32. The compact field holds $16\times7\times7=784$ values, or 3,136 bytes. Both use a 36,864-coefficient frozen kernel generated from a seed. The kernel, configuration, tensor memory and update costs are additional. For the primary run a dense implementation performs about 79.5 million multiply-accumulates per image before counting nonlinearities. No speed or total storage advantage is established.

### Why nonlinear evolution matters

With a linear update $A$, input embedding $E$ and measurement $R$, the scores would be $RA^T E(x)+RA^T P$, where the exponent counts updates and $P$ is padded with zeros in the other channels. Training $P$ could only add a constant score vector. With the nonlinear update, the evolving state changes the local slope of the activation. The same starting program can change how each input travels through the grid.

## Controls

[All ten evaluations](results/metrics.json) include confusion matrices and the number correct at every tick from zero through $T+2$. These interventions use the original frozen kernel and readout with no further optimization.

| Intervention | Overall | Compact | One pixel per site |
|---|---:|---:|---:|
| Trained state, scheduled tick | 97.10% | 91.13% | 94.76% |
| Read one tick early | 8.83% | 10.50% | 5.60% |
| Read one tick late | 12.42% | 19.38% | 17.79% |
| Zero initial program | 11.21% | 13.56% | 11.10% |
| Random program with equal norm | 9.91% | 5.89% | 7.28% |
| Shuffle whole program vectors between sites | 7.90% | 9.43% | 8.36% |
| Replace originally programmed channels with their blank-image trajectory | 11.35% | 10.51% | 8.92% |

After the first tick of the primary run, the RMS difference in the 60 originally programmed channels between real and blank inputs is 0.1692 over the first 256 examples. In the last control we overwrite those channels after every non-final tick using a separate blank-image run. This erases a large part of the working state as well as the image response. It shows dependence on those trajectories, with no causal comparison against an independently trained read-only program. The random and shuffled controls use one draw each with seed 28300.

The sharp timing effect concerns the ten measured channels at one site. It does not show that the full field has forgotten the answer. Longer runtime alone offers no guarantee of better predictions.

## Training and selection

We used the first 50,000 official training examples for optimization and reserved the last 10,000 for validation. Each training batch has 128 images, sampled with replacement. Small random affine transformations are training-only. Test inference uses the supplied grayscale images without centering, deskewing, or augmentation.

The [training script](src/train.py) passes a single tensor, $P$, to Adam. The rule is a registered buffer. Training unrolls the chosen number of ticks and backpropagates through them. We used four warm-up updates, a ramp and cosine decay, and an exponential moving average with coefficient 0.045. The archived states are the averaged fields selected by validation accuracy, breaking ties by lower cross-entropy. The initial checkpoint and ten subsequent checkpoints were considered. GPU training used mixed precision. Evaluation used FP32 with TF32 disabled.

An initial [1,000-step pilot](results/pilot/run.json) reached 82.31% on validation. We ran seven configurations, then five follow-ups guided by validation. The [comparison script](src/compare.py) records all settings, including training lengths, gain and augmentation. The [selection record](results/selection.json) was written before testing, including the two configurations to repeat, both raw-pixel variants and a matched pair. The official MNIST test set was already used by earlier studies in this repository.

<details>
<summary>Validation results for all 12 configurations</summary>

| Configuration | Learned values | Selected step after warm-up | Validation |
|---|---:|---:|---:|
| [compact](results/validation/compact/run.json) | 784 | 4000 | 88.19% |
| [wide](results/validation/wide/run.json) | 2,352 | 3600 | 93.19% |
| [wide128](results/validation/wide128/run.json) | 5,488 | 4000 | 94.42% |
| [fine](results/validation/fine/run.json) | 5,488 | 3500 | 94.91% |
| [fine784](results/validation/fine784/run.json) | 784 | 3500 | 85.46% |
| [slow](results/validation/slow/run.json) | 784 | 3150 | 83.77% |
| [fast](results/validation/fast/run.json) | 784 | 3500 | 89.54% |
| [small32](results/validation/small32/run.json) | 784 | 4400 | 89.28% |
| [compact12](results/validation/compact12/run.json) | 784 | 5500 | 90.82% |
| [fine64](results/validation/fine64/run.json) | 11,760 | 5850 | 97.18% |
| [pixel](results/validation/pixel/run.json) | 11,760 | 3420 | 94.42% |
| [pixel784](results/validation/pixel784/run.json) | 784 | 2880 | 71.70% |

</details>

## Verification

- [Structural tests](src/test_lattice.py) check that the optimizer can change only the initial condition, that the dynamics commute with joint translations, and that perturbations travel at most one cell per tick in each direction, including across boundaries. They also check image dependence, restarting from an intermediate state, batch independence and a NumPy implementation.
- [Independent replay](src/verify.py) reconstructs the tiles and fixed coefficients separately. It applies nine explicit toroidal shifts and FP64 matrix products per tick. The three main runs agreed with the convolution runtime on [all 30,000 predictions](results/replay.json). These are three predictions per test image. The script prints the number of differing decisions for each model. Rounding can vary across hardware.

## Run locally

Use the [repository environment](../../README.md#run-locally). The reference runs used a GeForce RTX 5080, PyTorch 2.8.0 with CUDA 12.8 and NumPy 2.3.5. Run the following from the repository root with the environment activated. The download command checks the MNIST archive and exits before training.

~~~sh
cd studies/oscillator-programs
python src/mnist_teacher.py --download-only
cd ../homogeneous-lattice
python -m unittest discover -s src
python src/verify.py
~~~

For inference, save your own light digits on a dark background as an unsigned 8-bit NumPy array of shape `(N, 28, 28)`. Only [the predictor](src/predict.py), [the lattice](src/lattice.py) and the desired state directory are required with NumPy and PyTorch.

~~~sh
python src/predict.py results/validation/fine64 images.npy
~~~

To retrain, run the following from `studies/homogeneous-lattice`. New results go into `runs/comparison/`. The evaluator measures accuracy by tick and runs the controls. The final command checks the three main runs against an independent implementation. GPU training may vary slightly.

~~~sh
python src/compare.py --group pilot
python src/compare.py --group followup
python src/replicate.py
python src/evaluate.py
python src/verify.py --root runs/comparison
~~~

For a single compact run, use the following command.

~~~sh
python src/train.py --out runs/compact12 --patch 4 --channels 64 --learned 16 --ticks 12 --gain 1.55 --steps 5500 --lr .04 --augment .6
~~~
