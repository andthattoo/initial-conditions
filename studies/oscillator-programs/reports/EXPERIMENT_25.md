# Experiment 25 · One fixed lattice for three classification tasks

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_24.md) · [Next](EXPERIMENT_26.md)

**Training only the 960 entries of $G$ yielded 86.16% single-pass accuracy on Fashion-MNIST and 87.16% on KMNIST.** The same decoder with its original gains reproduced 99.14% on MNIST. Switching tasks involved loading a different 3,840-byte matrix. The architecture and all 6,144 entries of $U,V$ stayed identical.

[Three gain matrices](../results/shared_25/programs.bin) · [Task switcher](../src/switch_g.py) · [Frozen choices](../results/shared_25/selection.json) · [Scores and confusion matrices](../results/shared_25/metrics.json)

## The controlled comparison

We asked whether the single-pass classifier from [Experiment 24](EXPERIMENT_24.md) can learn two new tasks while keeping everything except the 960 gains fixed. The MNIST reference is the original validation-selected single-view checkpoint, seed 24014. Both new tasks use exactly its training schedule, preprocessing and seed in the primary comparison. Two more seeds estimate run-to-run variation for each new task.

| Task | Validation | Single view | Test errors | Nine views | Gains |
|---|---:|---:|---:|---:|---|
| MNIST | 99.15% | **99.14%** | 86 | 99.23% | [G](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/g.bin) · [Run](../results/mnist_24/deskew_smooth_shift_sign_96_fresh_24014/run.json) |
| Fashion-MNIST | 86.75% | **86.16%** | 1,384 | 86.66% | [G](../results/shared_25/fashion/deskew_smooth_shift_sign_96_fresh_24014/g.bin) · [Run](../results/shared_25/fashion/deskew_smooth_shift_sign_96_fresh_24014/run.json) |
| KMNIST | 95.18% | **87.16%** | 1,284 | 87.84% | [G](../results/shared_25/kmnist/deskew_smooth_shift_sign_96_fresh_24014/g.bin) · [Run](../results/shared_25/kmnist/deskew_smooth_shift_sign_96_fresh_24014/run.json) |

Each percentage in the test columns measures top-1 accuracy on the official 10,000-image test split. Each row uses a single gains file. Nine views average scores over the same nine integer translations as Experiment 24, after deskewing. This adds computation and no learned values. The one-view score was chosen as the primary endpoint before training. We did not combine predictions from different seeds.

### What stayed fixed

The ten interaction maps obey the same law as before.

$$
W_b = U\,\mathrm{diag}(G_{b,:})\,V^\top, \quad
U,V\in\{-1,1\}^{32\times96}, \quad
G\in\mathbb{R}^{10\times96}.
$$

- A fixed generator with NumPy seed 24001 builds signed, permuted Hadamard banks. The concatenated FP32 patterns have SHA-256 `05f08c9a2e778e95d5ed9e53176f5bc2f34a7d824dfa61a869feef48c947894f`.
- We reuse [the exact spatial code](../src/spatial_g.py) for all tasks. Divide pixel intensities by 256, center and deskew each example from its own image moments, then apply the 5 × 5 patch map. Eight stages shift channel groups to neighboring sites and mix them using a shared map at every site. Each stage uses per-image normalization and SiLU. Smooth pooling follows the patch map and stages three and six. The final map reads the pooled channel means.
- Every task uses the same dimensions, offsets, pooling, activations and output scale. No fitted input statistics, task embeddings, learned biases, output adapters or running normalization statistics are added. Label names are display metadata.
- We reuse [the Experiment 24 optimizer](../src/train_g_only.py). Its only trainable tensor is a rescaled version of $G$. The export incorporates the fixed row scales. It checks the basis digest before and after each fit. At evaluation the three tasks share the same graph instance and the same two factor tensors.

### What changed

Each primary run starts from the same random gains. The two new runs fit their own class labels without loading any learned values from MNIST into the optimizer. The MNIST file is checked for provenance and reused unchanged for scoring. The primary models each need **960 FP32 values or 3,840 bytes** of learned data. The combined [11,520-byte bundle](../results/shared_25/programs.bin) concatenates the raw matrices in MNIST, Fashion-MNIST, KMNIST order. A task identifier selects the relevant slice. The shared decoder, labels, regenerated patterns and runtime memory are excluded from this size.

This tests reuse of an architecture across independently supervised tasks. The model requires a task choice at inference. The results do not establish zero-shot transfer, a shared learned representation, automatic task detection or an advantage over an equally small conventional CNN.

## Repeatability

| Task | Seed 24014 | Seed 25001 | Seed 25002 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 86.16% | 86.30% | 86.26% | 86.24% | 0.07 pp |
| KMNIST | 87.16% | 86.95% | 86.97% | 87.03% | 0.12 pp |

The sample standard deviations quantify variation across three training seeds evaluated on the same images. MNIST has one stored reference run here. These results apply to the particular lattice and training recipe tested here. The deskewing and augmentations were developed on digits. We did not retune them for clothing or Japanese characters.

## Why the validation numbers need care

For the primary KMNIST run, accuracy fell **8.02 percentage points** from validation to the official test. The [post-evaluation check](../results/shared_25/split_check.json) gives every class equal weight. Balanced accuracy was 95.20% on validation and 87.16% on test. **All ten classes had lower test recall for all three seeds.** Changes in class frequencies cannot explain the gap. This experiment does not identify its cause. No model was changed in response.

The validation column reports the checkpoint counts used by the original trainer. Re-evaluation with TF32 disabled changed a few of those counts by one image, including Fashion-MNIST from 86.75% to 86.74% for seed 24014. The test and split-check scores use the same FP32 settings.

## Which classes account for errors?

| Task | Lowest class recall | Most frequent directed error | Count |
|---|---|---|---:|
| MNIST | 6 (98.02%) | 5 → 3 | 8 |
| Fashion-MNIST | Shirt (53.20%) | Shirt → T-shirt/top | 220 |
| KMNIST | ha (80.10%) | ha → su | 88 |

Confusion matrices use true class on rows and predicted class on columns. The [full results](../results/shared_25/metrics.json) include per-class counts for each run. Counts above are from the single-view primary runs.

## Checks and protocol

The [dataset loader](../src/shared_data.py) validates all eight compressed IDX files against the published checksums, then checks the uncompressed shape, magic number, byte count and label range. The [Fashion-MNIST project](https://github.com/zalandoresearch/fashion-mnist) supplies images of clothing and accessories. The [Kuzushiji-MNIST project](https://github.com/rois-codh/kmnist) supplies the ten-class historical Japanese character dataset. We use the [torchvision IDX digests and label ordering](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py). The archived SHA-256 digests are recorded in each protocol and the evaluation output. The dataset archives stay outside version control. The digit gallery in Experiment 21 includes 60 MNIST examples and its prediction file includes test labels.

The [training entry point](../src/train_shared_g.py) requests training images and labels only. The first 50,000 examples fit the gains, and the final 10,000 serve as validation. Adam runs with five warm-up updates, then 17,500 scheduled updates, batch size 192, peak learning rate 0.039, affine strength 0.75 and smooth warp amplitude 0.5 pixels. The EMA coefficient is 0.025. Validation checks the initial state and ten equally spaced checkpoints, choosing most correct and breaking ties by lower cross-entropy. Efficient training uses CUDA graphs and mixed precision convolutions.

The [evaluator](../src/evaluate_shared_g.py) verifies the recipe, checkpoint rule, initial and final hashes, and training archive identity. It serializes the primary choices and bundle before loading any test arrays. Test inference uses FP32 and disables TF32. Replaying all seven matrices through [the independent implementation](../src/replay_shared_g.py) checks raw-pixel preprocessing, factor regeneration, explicit channel routing, normalization and output decisions.

Across 70,000 single-view decisions on 30,000 distinct test images, the two paths disagreed on **0**. The largest absolute score difference was 8.792e-5. This check covers the stored models and these test images.

## Run it

From the study directory, use the dependencies in [requirements.txt](../requirements.txt). For full scoring, the original MNIST archive must be available at `runs/mnist_21/mnist.npz` as in [Experiment 21](EXPERIMENT_21.md). The reference checkpoint and its selection file are in `results/mnist_24`.

```sh
python src/shared_data.py --download
python -m unittest discover -s src -p "test_*.py"
python src/evaluate_shared_g.py
python src/check_shared_gap.py
```

To repeat the full six fits in a fresh directory, with no change to the saved models, run the following. CUDA training can produce small numerical differences.

```sh
python src/train_shared_g.py --out runs/repeat25
python src/evaluate_shared_g.py --root runs/repeat25
```

For inference alone, use the bundle, [switch_g.py](../src/switch_g.py), [predict_digit_g.py](../src/predict_digit_g.py) and [verify_spatial_g.py](../src/verify_spatial_g.py) with NumPy and PyTorch. The input file contains a uint8 array of shape `(N,28,28)`, with light foreground and dark background. The switcher prints the predicted class index and label for each image.

```sh
python src/switch_g.py mnist digits.npy
python src/switch_g.py fashion clothes.npy
python src/switch_g.py kmnist characters.npy
```

When running outside the study directory, pass `--programs path/to/programs.bin`. The two learned programs for the new tasks are also available individually in the table above.
