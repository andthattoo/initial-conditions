# Experiment 24 · Can 960 gains classify handwritten digits?

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_23.md) · [Next](EXPERIMENT_25.md)

The validation-selected single-pass spatial model classified **9,914 of 10,000 test digits correctly (99.14%)** using 960 learned gains. The separately selected nine-view configuration scored **99.36%**. The unchanged flat graph with a data-independent basis scored 94.36% in its validation-selected configuration.

Single view · [raw gains](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/g.bin) · [run](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/run.json)

Overall selection · [raw gains](../results/mnist_24/deskew_shift_sign_96_fresh_24013/g.bin) · [run](../results/mnist_24/deskew_shift_sign_96_fresh_24013/run.json)

### Three useful operating points

| Learned gains | One view | Nine views | How it was chosen |
|---:|---:|---:|---|
| [960, smooth pooling](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/g.bin) | **99.14%** | 99.23% | Highest single-view validation accuracy |
| [960, ordinary pooling](../results/mnist_24/deskew_shift_sign_96_fresh_24013/g.bin) | 99.05% | **99.36%** | Highest validation accuracy across policies |
| [800, ordinary pooling](../results/mnist_24/deskew_shift_sign_80_fresh_24015/g.bin) | 98.68% | **99.08%** | Only 800-gain spatial trial |

Each row uses one file for both columns. The two 960-gain rows use exactly the same fixed $U,V$. They have different gains, pooling rules and training schedules. Comparing the columns *within* a row isolates the effect of translation averaging for that checkpoint. The two selected scores come from different checkpoints. A second smooth-pooling run with a new seed and longer schedule reached 99.20% in one pass. Its lower validation score kept it out of the primary selection.

The single-view selection has **29.7× fewer learned scalars** than the 28,480-parameter [original DNN](EXPERIMENT_21.md) and 6.17× fewer than the 5,920-parameter compact factorization. It trades those savings for a spatial graph with much more computation per image. The result establishes measured accuracy on this split. It gives no guarantee of 99% accuracy on new handwriting or across random seeds.

[Selection before test](../results/mnist_24/selection.json) · [All scores and replay checks](../results/mnist_24/metrics.json) · [Training](../src/train_g_only.py) · [Decoder](../src/predict_digit_g.py)

## What counts as a model-specific parameter?

We kept the interaction formula from [Experiment 23](EXPERIMENT_23.md).

$$
W_b = U\,\mathrm{diag}(G_{b,:})\,V^\top,\qquad
U,V\in\mathbb R^{32\times R},\qquad G\in\mathbb R^{10\times R}.
$$

Every one of the ten maps draws from the same $R$ rank-one patterns. Changing $G_{br}$ changes one pattern's strength in one map. Each spatial location receives the same map. **Only $G$ receives gradients.** The optimizer holds one tensor, expressed in fixed row units. We fold the units into the exported gains. No biases, learned normalization scales, running averages of activations, embeddings or fitted preprocessing constants accompany the export.

| Rank | Gains | Raw FP32 bytes | Entries in both fixed factors | Total if the factors came from MNIST |
|---:|---:|---:|---:|---:|
| 80 | 800 | 3,200 | 5,120 | 5,920 |
| 96 | 960 | 3,840 | 6,144 | 7,104 |

The gains file is a row-major little-endian array. Storage figures cover the learned payload. The architecture, basis recipe, seed, inference policy, decoder, generated arrays and working memory are additional costs. The number of gains measures learned scalars. It does not measure total description length, independent degrees of freedom after symmetries, or runtime.

## Frozen bases

- **Inherited.** Load the [80-term](../results/mnist_23/law_43.flw) or [96-term](../results/mnist_23/law_51.flw) augmented FP16 model. Try both its own initial gains and a fresh random initialization. The inherited factors encode information from MNIST and are excluded from the strict budget. Their original teacher saw the validation digits during training.
- **Gaussian.** Draw $U$ then $V$ from the standard normal distribution with NumPy generator seed 24001.
- **Cosine.** Use RMS-one DCT-IV modes. For term $r$ the destination and source modes are $r\bmod32$ and $(13r+7\lfloor r/32\rfloor)\bmod32$. The outer products are orthogonal.
- **Sign.** Generate 32 × 32 Hadamard matrices with row and column permutations and row signs from the same fixed seed 24001. Both factors start with the same bank, so gains of $1/32$ on that bank and zero elsewhere implement identity. Two further independent banks per factor give 96 columns. Rank 80 takes the first 80. The training seed controls the initialization of $G$ and minibatch sampling. It does not change the patterns.

## Keeping the original graph

The input consists of the same 192 low-frequency DCT coefficients as in Experiment 23. Six maps jointly produce the first 32 hidden values, followed by three 32-site transitions with ReLU and a ten-way linear readout. The strict configurations begin from fresh gains. The inherited warm starts measure how much accuracy the earlier fit can retain when only its gains are updated.

| Basis | Starting gains | Gains | Inherited values | Validation | Test | Files |
|---|---|---:|---:|---:|---:|---|
| Cosine | Fresh | 800 | 0 | 94.48% | 94.35% | [run](../results/mnist_24/flat_analytic_80_fresh_24011/run.json) |
| Cosine | Fresh | 960 | 0 | 94.43% | 94.48% | [run](../results/mnist_24/flat_analytic_96_fresh_24011/run.json) |
| Inherited | Fresh | 800 | 5120 | 93.60% | 93.60% | [run](../results/mnist_24/flat_learned_80_fresh_24011/run.json) |
| Inherited | Previous fit | 800 | 5120 | 97.76% | 97.69% | [run](../results/mnist_24/flat_learned_80_warm_24011/run.json) |
| Inherited | Fresh | 960 | 6144 | 93.78% | 93.85% | [run](../results/mnist_24/flat_learned_96_fresh_24011/run.json) |
| Inherited | Previous fit | 960 | 6144 | 97.89% | 97.46% | [run](../results/mnist_24/flat_learned_96_warm_24011/run.json) |
| Gaussian | Fresh | 800 | 0 | 93.87% | 93.63% | [run](../results/mnist_24/flat_random_80_fresh_24011/run.json) |
| Gaussian | Fresh | 960 | 0 | 94.71% | 94.36% | [run](../results/mnist_24/flat_random_96_fresh_24011/run.json) |

The best validation score among the strict flat runs came from 960 Gaussian-basis gains. Even the highest observed strict flat test score was only 94.48%. Reusing earlier MNIST patterns helped substantially when paired with the original gains. Freshly initialized gains on those inherited patterns reached at most 93.85% test accuracy here.

## Reusing the maps across the image

The spatial variants change the graph and train a classifier directly on digit labels. This changes the input representation, weight sharing, nonlinearities and depth together. It does not establish exact circuit transfer from the original DNN or isolate a single cause of the improvement.

1. Divide the grayscale values by 256. In deskewed variants compute the ink centroid and horizontal shear $s=\operatorname{Cov}(x,y)/\operatorname{Var}(y)$ for each image, using ink intensity as weight. Sample the source at $(c_x+u+s v,c_y+v)$ for centered output coordinates $(u,v)$ with bilinear interpolation and zero fill. No statistics come from other images.
2. Apply $W_0[:,0:25]$ to each 5 × 5 patch with one pixel of zero padding. Normalize over the whole 32-channel field of each sample, apply SiLU and pool.
3. At each of eight stages, leave eight channels in place and gather three channels from each of the eight neighbors, with zeros outside the field. Apply $W_1$ through $W_8$ in order and normalize as above. The local variant adds half of the incoming state before SiLU. Pool again after the third and sixth stages.
4. Ordinary pooling takes 2 × 2 maxima with stride two, rounding up. Smooth pooling takes 2 × 2 maxima with stride one and then 2 × 2 averages with stride two, rounding up. The latter gives field widths 26 → 13 → 6 → 3.
5. Average each channel spatially, normalize the 32 channel means within that image, then apply $2.5W_9[0:10,:]$. Normalization always uses a variance offset of $10^{-5}$.
6. One view uses this output directly. Nine views average the logits for all integer offsets in $\{-1,0,1\}^2$, applied after optional deskewing with zero fill. This reuses one gains file and costs nine network evaluations.

The smooth graph uses 9,312 entries from the generated maps. Reusing these entries across positions gives roughly 1.19 million weighted products per view, counting padded positions and skipping the known zeros in the shift kernels. The dense convolution implementation may perform more work. This estimate excludes map construction, normalization, activation, interpolation and pooling.

| Graph | Basis | Gains | Seed | One view val. | One view test | Nine view val. | Nine view test | Files |
|---|---|---:|---:|---:|---:|---:|---:|---|
| deskew local | Gaussian | 960 | 24012 | 98.62% | 98.81% | 99.04% | 99.15% | [run](../results/mnist_24/deskew_local_random_96_fresh_24012/run.json) |
| deskew shift | Gaussian | 960 | 24013 | 98.93% | 99.01% | 99.13% | 99.24% | [run](../results/mnist_24/deskew_shift_random_96_fresh_24013/run.json) |
| deskew shift | Sign | 800 | 24015 | 98.69% | 98.68% | 98.97% | 99.08% | [run](../results/mnist_24/deskew_shift_sign_80_fresh_24015/run.json) |
| deskew shift | Sign | 960 | 24012 | 98.78% | 98.61% | 98.92% | 98.96% | [run](../results/mnist_24/deskew_shift_sign_96_fresh_24012/run.json) |
| deskew shift | Sign | 960 | 24013 | 98.98% | 99.05% | 99.26% | 99.36% | [run](../results/mnist_24/deskew_shift_sign_96_fresh_24013/run.json) |
| deskew shift | Sign | 960 | 24014 | 99.07% | 99.15% | 99.11% | 99.22% | [run](../results/mnist_24/deskew_shift_sign_96_fresh_24014/run.json) |
| deskew shift | Sign | 960 | 24015 | 98.97% | 99.03% | 99.06% | 99.23% | [run](../results/mnist_24/deskew_shift_sign_96_fresh_24015/run.json) |
| deskew smooth shift | Sign | 960 | 24014 | 99.15% | 99.14% | 99.21% | 99.23% | [run](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/run.json) |
| deskew smooth shift | Sign | 960 | 24016 | 99.09% | 99.20% | 99.18% | 99.21% | [run](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24016/run.json) |
| local | Sign | 960 | 24011 | 98.24% | 98.40% | 98.73% | 98.88% | [run](../results/mnist_24/local_sign_96_fresh_24011/run.json) |
| shift | Cosine | 960 | 24011 | 98.18% | 98.54% | 98.76% | 98.84% | [run](../results/mnist_24/shift_analytic_96_fresh_24011/run.json) |
| shift | Gaussian | 960 | 24010 | 97.82% | 98.25% | 98.41% | 98.50% | [run](../results/mnist_24/shift_random_96_fresh_24010/run.json) |
| shift | Gaussian | 960 | 24011 | 98.67% | 98.70% | 98.88% | 99.05% | [run](../results/mnist_24/shift_random_96_fresh_24011/run.json) |

## Training and evaluation

The [training code](../src/train_g_only.py) checks the MNIST archive digest. It uses only the first 50,000 training digits for fitting and the remaining 10,000 for validation. The strict models start without teacher weights or targets. Loss is cross-entropy against the true label. The optimizer is Adam with five warm-up updates, a short ramp and cosine decay. The flat and spatial runs use batches of 384 and 192 respectively. Training on the GPU uses CUDA graphs and FP16 spatial convolutions. Validation checkpoints use the exponential moving average of the gains with update coefficient 0.025.

Random augmentation includes rotation, translation, scale and shear. Some runs also add a smooth displacement field from a bicubic interpolation of a 4 × 4 grid of independent Gaussian samples. Each run's `run.json` contains the exact settings, basis digest and validation curve. Earlier runs without a `warp` key use zero displacement. We inspected validation results between trials and chose additional configurations adaptively.

For each run, keep the checkpoint with the most correct validation labels, breaking ties by lower cross-entropy. The [evaluator](../src/evaluate_g_only.py) rebuilds the maps from disk, checks the basis digest, recomputes validation in FP32 with TF32 disabled, and records the gains file digest. Small differences from training-time checkpoint counts can arise from convolution precision. It separately selects the highest validation accuracy among all strict policies and among strict single views, using the same loss tiebreaker. It saves the selection before loading the official 10,000 test images. All test rows are reported. The comparisons are descriptive and share the same test examples.

The independent spatial decoder regenerates both factors and computes its own image transform, explicit channel shifts, matrix products and normalization. For the single-view selection it changed 0 decisions, with maximum absolute logit difference 8.106e-5. For the overall selection it changed 0 decisions, with maximum difference 2.342e-5. The eight flat models were replayed on the FP64 frequency ring, with 0 total decision differences across 80,000 comparisons. These replay checks cover the benchmark only.

A separate replay of the 800-gain spatial trial from the raw pixels changed zero decisions in both modes. Its largest absolute score differences were $6.35\times 10^{-5}$ or less in one view and $2.48\times 10^{-5}$ or less in nine views.

## Reproduction

Run from the study directory with the dependencies in [requirements.txt](../requirements.txt) and the original `mnist.npz` at `runs/mnist_21/mnist.npz`. The [Experiment 21 data loader](../src/mnist_teacher.py) contains its source URL and SHA-256 digest. The inherited controls also need the two FP16 files linked above. The spatial classifier can run independently.

```sh
python -m unittest discover -s src -p "test_*.py"
python src/evaluate_g_only.py
python src/evaluate_g_only.py --test
```

The first evaluation uses only validation data. The second regenerates the selection and test reports from the saved gains. To retrain in a fresh directory, use the commands below. CUDA kernels can introduce small run-to-run differences.

```sh
python src/train_g_only.py --out runs/repeat24
python src/train_g_only.py --out runs/repeat24 --arch deskew_local --kind random --rank 96 --seed 24012 --steps 10000 --batch 192 --lr 0.042 --strength 0.68
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind random --rank 96 --seed 24013 --steps 25500 --batch 192 --lr 0.038 --strength 0.8
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind sign --rank 80 --seed 24015 --steps 28500 --batch 192 --lr 0.038 --strength 0.85
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind sign --rank 96 --seed 24012 --steps 10000 --batch 192 --lr 0.042 --strength 0.68
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind sign --rank 96 --seed 24013 --steps 28500 --batch 192 --lr 0.038 --strength 0.85
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind sign --rank 96 --seed 24014 --steps 26000 --batch 192 --lr 0.039 --strength 0.75 --warp 0.5
python src/train_g_only.py --out runs/repeat24 --arch deskew_shift --kind sign --rank 96 --seed 24015 --steps 28500 --batch 192 --lr 0.038 --strength 0.85
python src/train_g_only.py --out runs/repeat24 --arch deskew_smooth_shift --kind sign --rank 96 --seed 24014 --steps 17500 --batch 192 --lr 0.039 --strength 0.75 --warp 0.5
python src/train_g_only.py --out runs/repeat24 --arch deskew_smooth_shift --kind sign --rank 96 --seed 24016 --steps 28500 --batch 192 --lr 0.039 --strength 0.75 --warp 0.5
python src/train_g_only.py --out runs/repeat24 --arch local --kind sign --rank 96 --seed 24011 --steps 8000 --batch 192 --lr 0.045 --strength 0.9
python src/train_g_only.py --out runs/repeat24 --arch shift --kind analytic --rank 96 --seed 24011 --steps 8000 --batch 192 --lr 0.045 --strength 0.9
python src/train_g_only.py --out runs/repeat24 --arch shift --kind random --rank 96 --seed 24010 --steps 3500 --batch 192 --lr 0.05 --strength 0.9
python src/train_g_only.py --out runs/repeat24 --arch shift --kind random --rank 96 --seed 24011 --steps 14500 --batch 192 --lr 0.042 --strength 1
python src/evaluate_g_only.py --root runs/repeat24 --test
```

To run the single-view model on a batch of uint8 images in a NumPy file with shape `(N,28,28)`, copy [predict_digit_g.py](../src/predict_digit_g.py), [verify_spatial_g.py](../src/verify_spatial_g.py) and the linked gains. Only NumPy and PyTorch are needed for this path.

```sh
python src/predict_digit_g.py g.bin images.npy --arch deskew_smooth_shift --kind sign
```

For either ordinary-pooling file in the three-row table, use `--arch deskew_shift --kind sign`. Add `--views 9` to reproduce the nine-view policy. The decoder derives the rank from the file length.
