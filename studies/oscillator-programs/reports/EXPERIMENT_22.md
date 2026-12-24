# Experiment 22 · Compressing the extracted MNIST lattice

[Study guide](../README.md) · [Setup and datasets](../README.md#reproducing-the-experiments) · [Previous](EXPERIMENT_21.md) · [Next](EXPERIMENT_23.md)

**A 40,206-byte ring matched all 10,000 test decisions, including the 293 mistakes.** It uses 5.68× less storage than the 228,394-byte FP64 oscillator from [Experiment 21](EXPERIMENT_21.md). A separate 201,928-byte lossless file preserves the complete exact program and its proof for every input.

[Interactive comparison of 85 candidates](../results/mnist_22/index.html) · [Full results](../results/mnist_22/metrics.json) · [Validation selections](../results/mnist_22/selection.json) · [Independent checks](../results/mnist_22/verification.json)

## Three different compression questions

1. **Can we preserve the exact function?** Yes. Encoding the integer tapes and rational scales losslessly takes 201,928 bytes. The recovered state is identical, and no coefficient was removed.
2. **Can we preserve the observed decisions?** Yes. The validation-selected adaptive ring uses 40,206 bytes. Its test logits differ, and targeted inputs expose differences in the chosen class.
3. **Can we shrink the number of coefficients and keep similar accuracy?** With a fixed cosine transform, 9,536 coefficients achieved 97.12% accuracy compared with the original 97.07%. That is 2.99× fewer coefficients. The predictions changed on 104 images.

| Standalone program | Coefficients | Bytes | Size reduction factor | Changed test decisions | Test accuracy |
|---|---:|---:|---:|---:|---:|
| [FP64 oscillator](../results/mnist_21/oscillator.npz) | 28,480 | 228,394 | 1.00× | 0 | 97.07% |
| [Lossless exact ring](../results/mnist_22/exact_ring.lr) | 28,480 | 201,928 | 1.13× | 0 | 97.07% |
| [16-bit oscillator](../results/mnist_22/oscillator16.bin) | 28,480 | 57,225 | 3.99× | 0 | 97.07% |
| [Adaptive ring, up to 14 bits](../results/mnist_22/budget_0.bin) | 26,304 | 40,206 | 5.68× | 0 | 97.07% |
| [Adaptive ring, up to 8 bits](../results/mnist_22/budget_10.bin) | 23,712 | 20,594 | 11.09× | 24 | 97.15% |
| [192 cosine features, 10 bits](../results/mnist_22/budget_100.bin) | 9,536 | 13,814 | 16.53× | 104 | 97.12% |

The size factor is the FP64 oscillator file size divided by the complete saved program size. File sizes include headers, scales, any feature selection and bit padding. The coefficient count covers the programmed linear maps. Metadata and quantizer scales are outside this count. The decoded programs use more working memory than their packed files. We measured storage and fidelity, with no inference speed claim.

## Experimental controls

We started from the extracted [rational ring](../results/mnist_21/exact_ring.json) and oscillator. The sweep used no private DNN weights. For refitted variants only the input map was estimated anew, using the extracted ring's preactivations as targets.

- The first 50,000 training images provided calibration statistics. Labels were unused.
- The other 10,000 training images formed a validation split for compression. The original DNN was trained on all 60,000 images, so validation disagreement can be optimistic.
- For each allowance of 0, 10 or 100 validation changes, the [sweep](../src/compress_mnist.py) chose the smallest candidate satisfying that allowance. Ties favor fewer validation changes, then name. It saved the names and bytes before measuring any of the candidates on the 10,000 test images. The 16-bit oscillator is an additional comparison from the sweep.
- All approximations execute their decoded coefficients in FP64. The precision column describes storage. The reference decisions come from exact arithmetic. Test labels enter the final accuracy and error analysis only.

| Allowed validation changes | Actual validation changes | Test changes | Teacher errors fixed | New errors |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 10 | 7 | 24 | 14 | 6 |
| 100 | 99 | 104 | 47 | 42 |

A change can also replace one wrong class with another. The slight accuracy gains are descriptive results from one checkpoint and one test set. In particular, the validation limits did not bound test disagreement. The 13-bit adaptive ring happened to match every test class at 36,910 bytes, but two validation disagreements excluded it from the zero-change selection.

## What was compressed

### Exact program

Every row of the integer tape can be encoded using the leading bit position and the width of the significant part after removing powers of two. [The lossless codec](../src/lossless_ring.py) omits the implicit leading bit, stores signs and remaining bits, and compresses the exponent metadata and all rational scales with XZ. A SHA-256 trailer checks integrity. The decoder reproduced every tape entry and scale and produced a byte-identical file on re-encoding.

The same 201,928 bytes amount to 2.75× compression relative to the 555,114-byte exact JSON, or 1.13× relative to 227,840 bytes of raw FP64 weights. Generic XZ compression of the JSON used 239,580 bytes. The smaller lossless gain against binary weights is the more informative comparison. We still store every independent tape entry.

### Local rotations and signed gains

[The oscillator codec](../src/oscillator_pack.py) quantizes angles on a symmetric uniform grid over $[-\pi,\pi]$. It shares one gain scale within each rotation block. The 16-bit file uses 56,960 bytes for the indices and 265 bytes for the header, dimensions and scales. This preserves the oscillator architecture. The 15-bit version changed one test prediction, the 12-bit version changed 13 and the 8-bit version changed 91.

### Direct ring coefficients and adaptive precision

The first map contains $784\times32=25,088$ of the 28,480 coefficients. [The packed ring](../src/packed_mnist.py) uses a symmetric signed grid with a row scale. The uniform baseline uses the same bit width throughout. Adaptive storage varies precision in the first map according to calibration pixel energy $E_j=\sum_i x_{ij}^2$.

$$
b_j=b+\operatorname{round}\left(\tfrac12\log_2(E_j/\max_k E_k)\right).
$$

A pixel with zero energy or fewer than two bits is omitted. Each halving of RMS intensity saves approximately one bit per incoming coefficient. Later maps retain $b$ bits. The file includes 784 width codes, 138 FP64 row scales and a six-byte header. On reload the decoder orders each coefficient by the tick when its input arrives at the corresponding site.

The 14-bit adaptive ring retained 716 pixels, removing 2,176 coefficients, a 7.64% reduction. Most of the storage savings came from precision. Its relative logit error was $2.40\times10^{-4}$. All 100,000 rounded reference scores differed from the compressed scores, even though each winning class stayed the same.

**Counterexample.** We set one omitted pixel to 255 and all others to zero, repeating this for each omitted pixel. Every compressed output was the zero vector, which chooses class zero under first-index tie breaking. The exact teacher chose a different class on all 68 probes. This directly rules out all-input equivalence.

### Compressing the input coordinates

We ranked pixels by $E_j\|A_{:j}\|_2^2$ and compared dropping columns, fitting a smaller map on the selected pixels, and fitting on low-frequency coefficients of a fixed orthonormal 2D discrete cosine transform. The cosine basis uses radial frequency order with deterministic ties. The transform is extra computation and needs no learned basis table.

For selected features $Z$ and original first-map preactivations $H=XA^\top$, the refit solves

$$
\hat A^\top=(Z^\top Z+\lambda I)^{-1}Z^\top H,\qquad
\lambda=10^{-8}\operatorname{tr}(Z^\top Z)/\dim(Z_{\rm row}).
$$

This matches preactivations before the first ReLU. Later maps are held fixed apart from quantization. At **exactly 13,814 bytes** the 192-pixel refit changed 507 predictions and scored 93.99%. The 192-frequency refit changed 104 and scored 97.12%. The choice of coordinates mattered even with the same coefficient budget. At 32 frequencies the 10-bit version fell to 92.05%.

## Reproduction

From the study directory, use the active Python environment and the data and artifacts from [Experiment 21](EXPERIMENT_21.md). The following reruns the sweep, verifies the saved programs, builds the offline chart and runs the new tests.

~~~powershell
$py = 'python'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B src/compress_mnist.py
& $py -B src/verify_compression.py
& $py -B src/view_mnist_compression.py
& $py -B -m unittest discover -s src -p "test_*.py"
~~~

For inference with just the saved programs and the runtime, supply a raw 28 by 28 image.

~~~python
from fractions import Fraction
from pathlib import Path
import numpy as np
from lossless_ring import unpack
from packed_mnist import predict

root = Path("results/mnist_22")
exact = unpack((root / "exact_ring.lr").read_bytes())
small = (root / "budget_0.bin").read_bytes()

def compare(pixels):
    x = np.asarray(pixels, dtype=np.uint8).reshape(784)
    reference = exact.run([Fraction(int(t), 256) for t in x])
    compressed = predict(small, x / 256.)
    return int(np.argmax(reference)), int(np.argmax(compressed))
~~~
