# Experiment 26 · What do three learned gain matrices share?

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_25.md) · [Next](EXPERIMENT_27.md)

**A single table of 256 numbers compressed the three programs from 11,520 to 3,404 bytes, a 70.45% reduction.** The configuration selected on validation achieved 99.17% on MNIST, 86.18% on Fashion-MNIST and 87.17% on KMNIST. All three single-view test scores were at least as high as the originals. Compression changed the predicted label on 317 of 30,000 images.

The evidence for a common pattern of **where** to put each value is much weaker. Most apparent alignment of the gains disappears after controlling for the shared initialization. Forcing even the closest corresponding gain coordinates to share one fitted scalar hurt at least one test score at every positive sharing level we tried.

[Selected 3,404-byte archive](../results/gains_26/archives/joint8.bin) · [Bit-exact 9,561-byte archive](../results/gains_26/archives/exact.bin) · [Run a compressed program](../src/run_compressed_g.py) · [All 101 results](../results/gains_26/metrics.json) · [Independent replay](../results/gains_26/audit.json)

## Three different meanings of preservation

- **Keep test accuracy on each task.** The shared table selected before test scoring met this criterion. Small score changes are descriptive. A gain of one to three additional correct examples is insufficient evidence of improved generalization.
- **Keep every test decision.** The 4,936-byte validation choice, [seed13](../results/gains_26/archives/seed13.bin), preserved every validation decision but changed eight test decisions, costing Fashion-MNIST one correct answer. The fixed [18-bit control](../results/gains_26/archives/row18.bin) reproduced all test decisions. The smallest observed archive with zero changes on both evaluation splits was [seed16](../results/gains_26/archives/seed16.bin) at 6,016 bytes, identified retrospectively. Neither result proves agreement for unseen inputs.
- **Keep the exact model.** The [lossless archive](../results/gains_26/archives/exact.bin) restores every bit in the original three FP32 gain matrices. With the same task selector and inference implementation, this is the original model for any input. The guarantee follows from recovering the original bytes.

Each result uses the [Experiment 25 bundle](../results/shared_25/programs.bin), the same U and V, the same smooth-pooling lattice, preprocessing and one forward pass per image. All 2,880 gains remain available after decoding. File sizes include decoder metadata, bit padding, masks, tables, scales, seeds where needed and checksums. They exclude generic decoder code and runtime memory. These are storage results. The decoder expands the gains before inference.

## What the smaller file contains

For task $t$, map $b$ and interaction pattern $r$, replace each gain with a lookup in a scalar codebook.

$$
\widehat G_{tbr}=C[I_{tbr}],\qquad
W_{tb}=U\,\mathrm{diag}(\widehat G_{tb,:})\,V^\top.
$$

| Component | Bytes |
|---|---:|
| One learned table of 256 FP16 values | 512 |
| Three 10 × 96 grids of one-byte indices | 2,880 |
| Header and CRC32 | 12 |
| **Complete archive** | **3,404** |

The [codec](../src/gain_codec.py) sorts all 2,880 gains, starts with singleton clusters, and repeatedly merges adjacent clusters with the smallest increase in squared error. It rounds the resulting centroids to FP16 and assigns every original gain to its nearest rounded value. This step uses no images, labels or further training.

**207 of the 256 values occur in all three tasks.** These common levels account for 2,721 of 2,880 index entries. Yet zero of the 960 positions uses the same index in all three programs. All 2,880 discrete assignments carry model information. Describing this as a 256-parameter classifier would omit most of the stored data.

Three independent 8-bit tables cost 4,428 bytes in the same container. Pooling their levels saves 1,024 bytes. Most of the savings from FP32 come from quantization. A simple 9-bit quantizer with one FP32 scale per row was 32 bytes smaller than the shared table and also preserved all test accuracies, but lost four correct KMNIST validation answers. This experiment does not establish a general compression advantage for a learned common table.

## Test results

The table shows top-1 accuracy on 10,000 official test images per dataset. Changes count all different predicted labels, including changes from one wrong label to another. The [validation file](../results/gains_26/selection.json) records the source counts, selected candidates and hashes before the test run.

| Archive | Bytes | MNIST | Fashion-MNIST | KMNIST | Changed labels |
|---|---:|---:|---:|---:|---:|
| [Original FP32](../results/shared_25/programs.bin) | 11,520 | 99.14% | 86.16% | 87.16% | 0 |
| [Bit-exact archive](../results/gains_26/archives/exact.bin) | 9,561 | 99.14% | 86.16% | 87.16% | 0 |
| [18-bit row control](../results/gains_26/archives/row18.bin) | 6,612 | 99.14% | 86.16% | 87.16% | 0 |
| [16-bit residual, exploratory](../results/gains_26/archives/seed16.bin) | 6,016 | 99.14% | 86.16% | 87.16% | 0 |
| [Direct FP16](../results/gains_26/archives/fp16.bin) | 5,772 | 99.14% | 86.15% | 87.15% | 5 |
| [13-bit residual, selected for agreement](../results/gains_26/archives/seed13.bin) | 4,936 | 99.14% | 86.15% | 87.18% | 8 |
| [12-bit row control](../results/gains_26/archives/row12.bin) | 4,452 | 99.15% | 86.17% | 87.17% | 18 |
| [Three 256-entry tables](../results/gains_26/archives/separate8.bin) | 4,428 | 99.15% | 86.21% | 87.24% | 118 |
| [One 256-entry table, selected for accuracy](../results/gains_26/archives/joint8.bin) | 3,404 | 99.17% | 86.18% | 87.17% | 317 |
| [9-bit row control, exploratory](../results/gains_26/archives/row9.bin) | 3,372 | 99.14% | 86.30% | 87.31% | 145 |
| [8-bit row control](../results/gains_26/archives/row8.bin) | 3,012 | 99.07% | 86.20% | 87.12% | 244 |

| Shared 8-bit table | Errors corrected | Correct predictions lost | Wrong to another wrong | Total changes |
|---|---:|---:|---:|---:|
| MNIST | 5 | 2 | 0 | 7 |
| Fashion-MNIST | 83 | 81 | 33 | 197 |
| KMNIST | 44 | 43 | 26 | 113 |

The [standalone decoder audit](../src/audit_gains.py) confirmed the stored decisions of eight archives across 240,000 comparisons. The additional observations about the smallest test-perfect decision archive and the 9-bit row control are exploratory. Use the original validation-selected result when citing the accuracy experiment.

## Does a common program explain the gains?

Each primary run started at the same seed, 24014. For each task and row we fitted and removed the projection onto that row’s initial vector $z_b$.

$$
a_{tb}=\frac{\langle G_{tb},z_b\rangle}{\langle z_b,z_b\rangle},
\qquad R_{tb}=G_{tb}-a_{tb}z_b.
$$

The fitted projections account for 43.9%, 46.5% and 46.6% of squared gain norm in MNIST, Fashion-MNIST and KMNIST. Here are the flattened cosine similarities from [the geometry analysis](../results/gains_26/geometry.json).

| Pair | Original | After removing the initial direction | Central 95% of row-wise shuffles |
|---|---:|---:|---:|
| MNIST / Fashion-MNIST | 0.465 | 0.027 | −0.069 to 0.058 |
| MNIST / KMNIST | 0.477 | 0.051 | −0.062 to 0.071 |
| Fashion-MNIST / KMNIST | 0.505 | 0.081 | −0.061 to 0.067 |

The shuffle control independently permutes columns within each residual row of the second task 2,048 times. Only the last primary pair exceeds the upper endpoint. This is a descriptive check with three comparisons. Some task-specific pattern may survive the control, and projection can also remove useful learned structure.

**Changing the seed matters.** Across three matched training seeds for Fashion-MNIST and KMNIST, mean raw cosine was 0.478. Across six mismatched pairs it was −0.027. After projection these means were 0.056 and −0.003. The latter observations reuse checkpoints, and only one MNIST initialization is available for this comparison.

The first singular direction of the 3 × 960 stack accounts for 65.52% of squared norm before projection and 36.96% after projection. The residual stack needs all three components for 90%. The 30 × 96 row stack needs 23 components for 95% before projection and 25 after it. A direct [rank-two task approximation](../results/gains_26/archives/rank2.bin) scored 92.20%, 28.57% and 17.00%. Even the least-squares approximation of the coefficients can change the function drastically.

As an additional linear check, all 96 interaction patterns remain linearly independent in the used patch, hidden and readout maps, including the readout after taking differences between classes. This rules out a simple linear nullspace reduction inside one map. It says little about nonlinear equivalences across the whole network.

## Can corresponding coordinates be tied?

For each of 960 positions, compute the variance across the three original programs. Share the $k$ lowest-variance positions and keep all other gains independent. The resulting parameter count is $2880-2k$. Start shared values at their mean. The [refit](../src/tie_gains.py) uses a single differentiable vector with a fixed index map, leaving the substrate frozen.

| Shared positions | Free FP32 gains | Bytes | Selected step | MNIST | Fashion-MNIST | KMNIST |
|---:|---:|---:|---:|---:|---:|---:|
| [0](../results/gains_26/archives/near0_32.bin) | 2,880 | 11,532 | 4800 | 99.14% | 86.19% | 87.22% |
| [60](../results/gains_26/archives/near60_32.bin) | 2,760 | 11,172 | 700 | 99.12% | 86.20% | 87.20% |
| [120](../results/gains_26/archives/near120_32.bin) | 2,640 | 10,692 | 3500 | 99.16% | 85.87% | 87.23% |
| [240](../results/gains_26/archives/near240_32.bin) | 2,400 | 9,732 | 4800 | 98.91% | 85.49% | 86.71% |
| [480](../results/gains_26/archives/near480_32.bin) | 1,920 | 7,812 | 2400 | 98.45% | 83.12% | 84.89% |
| [720](../results/gains_26/archives/near720_32.bin) | 1,440 | 5,892 | 4800 | 97.84% | 79.01% | 76.22% |

All nonzero sharing levels include a 120-byte position mask. The untied control measures what continued training alone can do. Directly averaging the closest 240 positions without retraining scored 95.28%, 62.69% and 56.11%. Joint fitting recovered much of that loss. None of the tested positive sharing levels preserved the three test scores simultaneously, including the quantized variants.

Every update used 96 examples per task from the original first 50,000 training images. The objective averaged 60% label cross-entropy and 40% temperature-scaled teacher KL over the three tasks, at temperature 2. Frozen teachers were the original three programs evaluated on the same augmented images. Adam used five warm-up updates, a short ramp and cosine decay, followed by checkpoint evaluation of a moving average. The main 0, 240, 480 and 720 runs used 6,000 steps at peak rate 0.011. The 60 and 120 follow-ups used 3,500 steps at 0.004. These follow-ups vary more than the mask. Only the main sweep has the schedule-matched untied control.

For each level we selected a nonzero checkpoint by largest worst-task change in validation correct counts, breaking ties by total change and then summed loss. The [fit histories](../results/gains_26/fits) and expanded checkpoint arrays are research artifacts and are unnecessary for deployment.

## Other encodings and selection

- The row codec stores an FP32 scale for each active group and signed integers packed at a fixed width. The residual variant regenerates the seed-24014 normal draws from a stored 32-bit seed, stores 30 fitted FP32 projections and codes the remaining values with 30 scales. The seed belongs to this format and is counted.
- The [lossless codec](../src/lossless_gain.py) codes exponents, signs and the highest fraction bits adaptively and stores 22 low fraction bits literally. The sign model can use the signs of earlier tasks at the same position. Three separate archives total 9,638 bytes. Their joint archive saves 77 more bytes, including shared container overhead.
- The [sweep](../src/compress_gains.py) used the original validation images only to choose among **101** archive candidates. A score-preserving candidate had to match or exceed every original validation count separately. A decision-preserving candidate had to match every validation label prediction. We minimized file size, breaking ties by fewer changed decisions and then file name. The chosen files were frozen by checksum before scoring all candidates on the test sets. The original task benchmarks were already known.
- The experiments measure compression of these three trained models. They do not prove a universal gain vocabulary or an optimal compression limit.

## Reproduce

From the study directory, use the [Experiment 25 datasets and saved gains](EXPERIMENT_25.md). The published checkpoint histories suffice to repeat the sweep. The first two commands below additionally reproduce joint training. CUDA kernels can introduce minor numerical variation.

```sh
python src/tie_gains.py --folder runs/repeat26/fits
python src/tie_gains.py --folder runs/repeat26/fits --counts 60 120 --steps 3500 --lr .004
python src/compress_gains.py --root runs/repeat26
python src/compress_gains.py --root runs/repeat26 --test
python -m unittest discover -s src -p "test_*.py"
```

With the published fits, use `python src/compress_gains.py` and then `python src/compress_gains.py --test`. Use `python src/audit_gains.py` for the published archive audit.

To run the [shared table](../results/gains_26/archives/joint8.bin) on a uint8 NumPy batch shaped `(N,28,28)`, choose `mnist`, `fashion` or `kmnist`. No original gains are required. The expansion command writes to a new file.

```sh
python src/run_compressed_g.py results/gains_26/archives/joint8.bin --task fashion --images clothes.npy
python src/run_compressed_g.py results/gains_26/archives/exact.bin --expand recovered.bin
```

The [runner](../src/run_compressed_g.py) uses [gain_codec.py](../src/gain_codec.py), [lossless_gain.py](../src/lossless_gain.py), [switch_g.py](../src/switch_g.py), [predict_digit_g.py](../src/predict_digit_g.py) and [verify_spatial_g.py](../src/verify_spatial_g.py). Expansion requires NumPy. Inference also requires PyTorch.
