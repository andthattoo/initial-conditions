# Experiment 03 · Compressing the four-head value table

**For identical outputs, the lossless table saves 13.9%. For a smaller file with almost unchanged accuracy, the five-bit table is 6.22× smaller.** Five bits preserved the original test count and cost one correct answer on 4,096 new queries. The accuracy difference is small, but individual answers can change.

[Interactive results](results/qwen3_03/index.html) · [Lossless model](results/qwen3_03/lossless.npz) · [Five-bit model](results/qwen3_03/q5.npz) · [Exploratory three-bit model](results/qwen3_03/projection_q3.npz)

## What changes?

The frozen [Experiment 02 lattice](EXPERIMENT_02.md) uses a complex phase code to retrieve a word and a separate table to predict Qwen's four attention head outputs. We compressed only the second table. It contains 192 words × 4 heads × 128 float32 coefficients, or 393,216 bytes. All other parameters, including the 96 KiB phase code, remain unchanged. The dynamic state still uses 96 KiB per sequence.

The score is full-vocabulary next-token accuracy with the four final-position outputs replaced in Qwen3-0.6B. The baseline uses the original lattice's FP32 table. Standalone word retrieval happens before looking up the table and remains the same by construction, at 767/768 on the original test and 4,092/4,096 on the new set. It cannot detect damage to the head outputs.

| Format | Table bytes | Table reduction factor | Whole NPZ bytes | Original test | Fresh test |
|---|---:|---:|---:|---:|---:|
| Original FP32 | 393,216 | 1.00× | 503,632 | 457/768 | 2,323/4,096 |
| Lossless | 338,690 | 1.16× | 449,106 | 457/768 | 2,323/4,096 |
| **Five bits** | **63,244** | **6.22×** | **173,660** | **457/768** | **2,322/4,096** |
| Mixed 4/5/3/2, norm adjustment | 44,676 | 8.80× | 155,092 | 456/768 | 2,311/4,096 |
| Mixed 4/5/3/2, projection adjustment | 44,676 | 8.80× | 155,092 | 454/768 | 2,314/4,096 |
| Three bits, projection adjustment¹ | 38,476 | 10.22× | 148,892 | 455/768 | 2,319/4,096 |

¹ The final row is a secondary analysis using the convolution form of the same recurrence. All other rows use the deployed streaming recurrence. We verified lossless reconstruction by comparing the bytes of the full table and every resulting head write, then reused the identical FP32 predictions.

### What equal accuracy can hide

The five-bit streaming model changed Qwen's most likely word on 20/768 original queries, gaining five correct and losing five. On the fresh set it changed 105/4,096 top predictions, gaining 20 and losing 21. The paired accuracy change was **−0.024 percentage points**, with a 95% bootstrap interval of **−0.317 to +0.269**. Average correct-token log probability fell by 0.00152 nat. These observations cannot establish exact equivalence or a universal compression limit.

Each group contains four related queries. We sampled 1,024 whole groups with replacement 5,000 times for the fresh interval. We used the same procedure with the 192 original test groups. The [paired streaming results](results/qwen3_03/stream_fresh.json) include correct counts, changed predictions, per-head output errors and target log probabilities. The experiment covers synthetic copying within a fixed vocabulary and a single trained lattice. End-to-end Qwen compression, latency and peak runtime memory were outside this measurement.

## Encoding

[packed_values.py](packed_values.py) stores a 12-byte header with the shape and four bit depths. For a b-bit head, 24,576 integer indices select among $2^b$ FP16 scalar levels shared by that head. Each word and head has a separate FP16 scale. The table occupies

```math
12 + \sum_{h=1}^4 \left[3072 b_h + 384 + 2^{b_h+1}\right]\quad\text{bytes}.
```

At five bits this is 61,440 bytes of indices, 1,536 bytes of scales, 256 bytes of levels and the 12-byte header. No dense FP32 copy is stored in the packed models. The loader unpacks the requested rows into temporary float32 arrays for the readout. The byte counts measure stored data, including all decoding metadata. The complete file also contains the phase code, gains, bias, alphabet, lattice law and NPZ overhead.

For each head, 24 alternating iterations fit scalar levels and per-row scales to the original table. Given indices and levels $q_i$, the least-squares scale is $(x^Tq)/(q^Tq)$. We round scales and levels to FP16 and reassign codes. No Qwen retraining or answer labels enter this fit. Lossless mode instead transposes the bytes of the original FP32 values in 32-word blocks and compresses the byte planes with DEFLATE. An indexed lookup expands just the blocks covering the requested rows.

## How we chose a format

[compress_values.py](compress_values.py) screened FP16, 1–8 bits, a zero-table control, four isolated two-bit head changes and twelve mixed allocations. A larger change in mean absolute target log probability under the isolated perturbation gave that head more bits. The [selection plan](results/qwen3_03/plan.json) used only the 384 validation examples. We chose the smallest table with no drop in correct answers, at least 98% top-token agreement and no more than 0.02 nat loss of average target log probability. Five bits qualified with 213 correct against 212 and seven changed predictions. No quantized candidate reproduced all validation predictions.

The initial sweep used the fast convolution evaluated at the queried site. [verify_values.py](verify_values.py) repeated the primary comparisons using the step-by-step recurrence and reloaded packed files. It matched the saved Experiment 02 reference predictions and log probabilities on the original test. Small rounding differences can change individual logits between convolution and streaming, so each comparison uses its own paired baseline.

[fresh_bindings.py](fresh_bindings.py) generated new quartets using seed 7301 with the same vocabulary, test delay schedule, shared-ending balance and paired successor edits. Every new two-word address was absent even among adjacent fillers in the entire original dataset. The four selected Qwen heads are L16H14, L21H8, L3H10 and L24H6 in that order. We used the same checkpoint and bfloat16 inference as Experiment 02, with batch size 32.

### Where quality starts to fall

The [initial sweep on new data](results/qwen3_03/fresh.json) measured 2,307 correct at four bits, 2,288 at three, 2,146 at two and 1,844 at one. Some higher precisions gained a few examples on this split. They all lost at least one on the [original test](results/qwen3_03/test.json). We kept the validation choice fixed.

The exploratory follow-up tested two scale corrections. For original vector $x$ and quantized vector $y$, the norm correction multiplies the scale by $\|x\|/\|y\|$. The projection correction uses $\|x\|^2/(x^Ty)$ to restore the component along $x$. Neither needs extra stored bytes. For each family we selected the smallest validation candidate with no reduction in correct answers, at least 96.5% agreement and no more than 0.01 nat average target log probability loss. Both chose 4/5/3/2 bits. Neither beat the five-bit primary choice on held-out accuracy.

The [separate projection sweep](results/qwen3_03/projection.json) improved three-bit accuracy from 2,288 to 2,319 on the 4,096 fresh queries. That is four fewer correct than FP32. It changed 129 top predictions and lost two correct on the original 768. These follow-ups reuse the evaluation examples and should be treated as exploratory.

## Use the saved files

The normal NumPy loader supports the original and compressed formats. Keep [phase_memory.py](phase_memory.py) and [packed_values.py](packed_values.py) together. No original table or Qwen checkpoint is needed to run the lattice.

```python
from phase_memory import Memory

m = Memory.load("results/qwen3_03/q5.npz")
x = m.alphabet[:128].copy()
x[-2:] = x[40:42]
answer, writes, read = m.predict(x[None, :])
assert answer[0] == x[42]
print(m.table.nbytes, writes.shape)  # 63244 (1, 4, 128)
```

For identical values load `lossless.npz` instead. For the exploratory three-bit version use `projection_q3.npz`.

## Reproduce

Use the [Experiment 02 environment](EXPERIMENT_02.md#reproduce-the-experiment) with its saved base memory, summary, local Qwen checkpoint and `runs/qwen3_02/examples.npz`. To regenerate the original inputs alone, run the following from the repository root in Python with the experiment environment active.

```python
from pathlib import Path
import numpy as np
from bindings import make_bindings
from check_env import Vocabulary, snapshot

folder = Path("runs/qwen3_02")
folder.mkdir(exist_ok=True, parents=True)
if not (folder / "examples.npz").exists():
    np.savez(folder / "examples.npz", **make_bindings(Vocabulary(snapshot()), seed=2027))
```

The comparison scripts check the checkpoint revision using the snapshot directory name. For the published summaries, use a directory named `c1899de289a04d12100db370d81485cdf75e47ca`. If several versions are cached, pass the path to that directory in `snapshot()` above and to `--model` below.

The following PowerShell sequence writes a separate repeat under `runs/repeat03` and `results/repeat03`.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest -v
& $py -B -u compress_values.py --run runs/repeat03 --output results/repeat03
& $py -B -u verify_values.py --run runs/repeat03 --output results/repeat03
& $py -B -u verify_values.py --run runs/repeat03 --output results/repeat03 --projection-curve
& $py -B view_compression.py --output results/repeat03
```

The original results live under `results/qwen3_03`. Per-query predictions are in the ignored local run folder. The original FP32 file remains unchanged.
