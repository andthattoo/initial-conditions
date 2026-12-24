# Experiment 23 · Generating lattice interactions from shared patterns

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_22.md) · [Next](EXPERIMENT_24.md)

**One formula generated all 9,536 interactions of the frequency-domain lattice.** The configuration chosen before test evaluation reached 97.19% MNIST accuracy. The original DNN reached 97.07% and the previous 192-frequency model reached 97.12%. In a follow-up, an 8,372-byte version with 5,920 fitted numbers averaged **97.47%** across five fits.

[Explore the generated coefficients](../results/mnist_23/index.html) · [72-model sweep](../results/mnist_23/metrics.json) · [Five-seed results](../results/mnist_23/replication.json) · [Isolated verification](../results/mnist_23/verification.json)

The generator needed training against the original lattice's internal activations and output probabilities. Fitting the coefficient values alone failed. The trained generator preserves classification accuracy on this benchmark, but changes individual decisions. It does not carry the all-input equality proof from [Experiment 21](EXPERIMENT_21.md).

## The law

Take the 192 lowest radial frequencies of the orthonormal 2D discrete cosine transform of a 28 × 28 image, breaking radius ties in row-major order. Split those inputs into six consecutive groups of 32. Each group feeds the same 32 sites. Three more blocks connect hidden layers and a final block contributes ten outputs. These ten blocks use **one shared set of separable patterns**.

$$
W_b(i,j)=\sum_{r=1}^{R}G_{br}U_{ir}V_{jr}.
$$

Each term is an outer product of a destination profile $U_{:r}$ and source profile $V_{:r}$. The mixing weight $G_{br}$ sets that pattern's strength and sign in block $b$. Only the first ten rows of the last block are used. This is a canonical polyadic tensor factorization with shared factors across all five maps. The form was chosen in advance. The profiles are learned, so this is a parameterized mathematical rule.

The [standalone decoder](../src/frequency_law.py) stores three arrays of shapes $10\times R$, $32\times R$ and $32\times R$. There are $74R$ fitted numbers. The six frequency groups use the same local column indices, and all later layers reuse both profiles.

At tick $t$, site $i$ receives source $j=(i-t)\bmod 32$. Its accumulator adds $W_b(i,j)x_j$. The streaming implementation generates the current tick's coefficients from the three arrays and discards them after use. The first six groups accumulate before the first ReLU. Each subsequent hidden map has its own ReLU. The readout is linear. This gives 320 ticks after the DCT, with no full interaction table in the streaming path. Generating a weight requires a sum of $R$ terms. Lower storage can cost extra computation.

## Results

The following individual programs use the same 10,000 test images. Changes count differences in predicted digits from the original DNN. The last row is a follow-up using the initial seed.

| Program | Fitted values | File bytes | Accuracy | Changes | Relative logit error |
|---|---:|---:|---:|---:|---:|
| [Original FP64 oscillator](../results/mnist_21/oscillator.npz) | 28,480 | 228,394 | 97.07% | 0 | $5.46\times10^{-15}$ |
| [Previous 192-frequency ring](../results/mnist_22/budget_100.bin) | 9,536 | 13,814 | 97.12% | 104 | 6.45% |
| [96 terms, 12 bits, selected on validation](../results/mnist_23/selected.flw) | 7,104 | 11,820 | 97.19% | 270 | 29.21% |
| [128 terms, FP16, closest on validation](../results/mnist_23/faithful.flw) | 9,472 | 18,956 | 97.23% | 124 | 7.86% |
| [80 terms, balanced 10-bit](../results/mnist_23/replicas/r80_0_balanced10.flw) | 5,920 | 8,372 | 97.61% | 240 | 28.38% |

The compact follow-up saves **37.9% of the fitted coefficients and 39.4% of the bytes** relative to the 192-frequency ring. Its 8,372 bytes comprise 7,400 bytes for 5,920 ten-bit codes, 960 bytes for 240 FP32 quantization scales and a 12-byte header. All sizes include model metadata. The shared decoder itself, working memory and offline training data are excluded. The 27.28× size ratio against the original FP64 oscillator combines feature reduction, factor sharing and precision changes. The direct comparison with Experiment 22 is 1.65×.

The compact example corrected 134 teacher mistakes and introduced 80 new ones. Another 26 cases changed from one incorrect class to another. Every logit differed from the exact teacher. For applications that need matching decisions, the [40,206-byte ring from Experiment 22](../results/mnist_22/budget_0.bin) still has stronger empirical fidelity.

## What had to be learned

At fixed $R=80$ and FP16 storage, the following comparison isolates the fitting protocol from the number of parameters.

| Stage | Test accuracy | Changes | Relative logit error |
|---|---:|---:|---:|
| Direct coefficient fit | 12.76% | 8,715 | 189.31% |
| Regularized first map, then coefficient fit | 52.97% | 4,655 | 78.63% |
| Activation and probability distillation | 96.97% | 187 | 12.82% |
| Additional training with transformed inputs | 97.72% | 236 | 28.47% |

The final stage increased digit accuracy while reducing fidelity to the original teacher. That distinction matters for circuit extraction.

1. **Direct fit.** Recover the five maps from the [Experiment 22](EXPERIMENT_22.md) clock program in radial order. Use 90 alternating least-squares sweeps with block RMS normalization and imputation of unused readout rows. A single block relative error can hide cancellations on actual inputs. The first map in particular has large coefficients along poorly sampled combinations of frequencies.
2. **Regularized fit.** For calibration pixel matrix $X$, radial DCT features $Z$ and the extracted ring's first map $A$, approximate $XA^\top$ using $Z$. Use a ridge penalty of $0.01\,\mathrm{tr}(Z^\top Z)/192$. Only the initial first map changes before factorization. The heatmap's reference uses this regularized target and the original downstream maps.
3. **Distillation.** Optimize only $G,U,V$ against hidden ReLU outputs and logits from the original full-input ring. Use Adam, batches of 768 and 7,000 scheduled updates. The loss combines a cross-entropy against the ring's soft predictions at temperature 2 with RMS-normalized squared errors on the four states and logits. The state-matching weight decays from 2 to 0.15.
4. **Augmentation.** Continue for 9,000 scheduled updates. Mix two copies of the original calibration split with six random transformations per image. Transformations include translations of up to 1.5 pixels per axis, angles up to 11.25 degrees and scale factors from 0.9 to 1.1. The target distribution comes from the clean ring scores at temperature 1.5. Intermediate and logit matching uses the actual transformed input, with its weight decaying to 0.018. Each optimization stage also performs five warm-up updates.

The [target builder](../src/frequency_targets.py) reads the extracted rational ring and computes calibration targets in FP32. We used the first 50,000 training images without labels to fit the factors. No private DNN weights or MNIST labels entered the optimizer. The remaining 10,000 training images measured agreement with the exact ring. The original teacher had already trained on those images. Test labels were used for reporting.

### Selection and repetition

The [sweep](../src/train_frequency_law.py) covered nine term counts from 16 to 128. Each count produced two FP16 coefficient-fit controls and two distilled variants at 10, 12 and 16 bits. The [frozen selection](../results/mnist_23/selection.json) chose the smallest augmented artifact with at most 200 validation changes, with ties broken by fewer changes. It used the full 200 and changed 270 test decisions. The validation limit applied only during selection.

We retained that configuration and investigated the 80-term model after inspecting the sweep. The [replication](../src/replicate_frequency_law.py) reran both configurations with four fresh seeds. Each group below includes the initial run. The same test set was used for every fit, so the ranges measure variation across training seeds. They do not measure uncertainty on new datasets.

| Configuration | Bytes | Mean accuracy | Five-run range | Mean changes |
|---|---:|---:|---:|---:|
| Selected 96 terms, 12 bits | 11,820 | 97.33% | 97.19–97.43% | 253.2 |
| 96 terms, plain 10 bits | 10,044 | 96.16% | 95.36–97.12% | 380.6 |
| 96 terms, balanced 10 bits | 10,044 | 97.43% | 97.37–97.51% | 239.4 |
| 80 terms, FP16 | 11,852 | 97.50% | 97.21–97.72% | 241.2 |
| 80 terms, plain 10 bits | 8,372 | 96.64% | 95.68–97.20% | 324.8 |
| 80 terms, balanced 10 bits | 8,372 | 97.47% | 97.25–97.61% | 242.6 |

### Why rescaling helped

The ten-bit codec sets one scale per factor column. If one layer's mixing weights dominate a column, the other layers get little precision. Because the network has no biases and ReLU is positively homogeneous, multiplying the five maps by positive constants $c_1,\ldots,c_5$ leaves the function unchanged in exact arithmetic when their product is one.

Let $s_\ell$ be the RMS mixing amplitude of layer $\ell$, grouping the six first-layer blocks together. Set

$$
c_\ell=\frac{(\prod_k s_k)^{1/5}}{s_\ell}.
$$

Multiply the corresponding rows of $G$ by $c_\ell$ before rounding. The five multipliers cancel and require no additional stored numbers. The paired plain and balanced ten-bit tests both start with the same FP16 factors for each seed. At 80 terms, balancing recovered 0.83 percentage points on average at the same file size. This is a follow-up analysis after the initial sweep.

## Verification and reproduction

[The verifier](../src/verify_frequency_law.py) runs each of the three named sweep files and the two initial-seed balanced files in a clean Python process with decoder code, a single program and the input pixels. It compares streaming execution against cached maps. A separate decoder computes an explicit cosine basis, then evaluates both a direct contraction in rank space and a literal 32-site ring. All implementations agreed on every class for all five programs. Maximum absolute differences between independent implementations were below $6\times10^{-13}$. These checks establish correct execution of the generator. They do not prove equality to the original network.

From the study directory with the previous MNIST artifacts, the saved models can be verified without rerunning training.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/verify_frequency_law.py
& $py -B src/view_frequency_law.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

For a fresh run, execute the following before verification. The recorded run used PyTorch 2.8 with CUDA on an RTX 5080. Training and numerical factorization may vary across environments. The saved files capture the measured programs.

~~~powershell
& $py -B src/train_frequency_law.py
& $py -B src/replicate_frequency_law.py
~~~

To run the compact example with only the decoder and one artifact, provide a 28 by 28 image of raw pixels.

~~~python
from pathlib import Path
import numpy as np
from frequency_law import stream

program = Path("results/mnist_23/replicas/r80_0_balanced10.flw").read_bytes()

def classify(pixels):
    x = np.asarray(pixels, dtype=np.float64).reshape(784) / 256
    scores = stream(program, x)
    return int(np.argmax(scores)), scores
~~~

The main result is evidence for a compact shared parameterization of this classifier. Whether the original network used that structure internally remains open. A stronger test would freeze the two profiles and fit just the ten sets of mixing weights on a separately trained classifier.
