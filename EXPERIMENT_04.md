# Experiment 04 · Generating phases on demand

**A polynomial formula replaced both phase tables with no observed loss of aggregate copying accuracy.** The five-bit lattice fell from 173,660 to 75,364 bytes, saving 56.6% of the file. The selected rule retrieved 4,094 of 4,096 new successors. With the four Qwen3-0.6B outputs replaced, the model got 2,455 correct compared with 2,450 for stored phases.

[Explore the phase diagrams and results](results/qwen3_04/index.html) · [Load the selected lattice](results/qwen3_04/poly31.npz) · [Inspect the rule](phase_rules.py) · [New evaluation data](results/qwen3_04/new.json)

## What changed?

The [five-bit model](results/qwen3_03/q5.npz) used two phase banks, each storing 192 words × 32 channels of complex64 values. The successor phases came from random projections of the original Qwen value prototypes. The first cue word had independent pseudorandom phases. Together these occupied 98,304 bytes.

We froze the word alphabet, five-bit value table, fitted gains and biases, ring update, decoder and Qwen checkpoint. We supplied a new deterministic formula for both banks. There was no additional training. The model stores an eight-byte descriptor containing a format identifier, rule index, modulus and seed field. The selected rule uses no seed. The code implementing the formula lives in Python, outside the model file.

[The loader](phase_memory.py) generates the phases for each requested word in the sequence. To compare a readout with all 192 possible successors, it generates 32 candidates at a time. Neither bank needs to be permanently materialized. The dynamic state of the two ring banks still uses 96 KiB per sequence. Temporary arrays, software and the running Qwen model are separate from the file sizes.

| Saved lattice | Bytes | Size |
|---|---:|---:|
| [Experiment 02, FP32 values and stored phases](results/qwen3_02/memory.npz) | 503,632 | 491.8 KiB |
| [Experiment 03, five-bit values and stored phases](results/qwen3_03/q5.npz) | 173,660 | 169.6 KiB |
| [Experiment 04, five-bit values and generated phases](results/qwen3_04/poly31.npz) | **75,364** | **73.6 KiB** |

This is 2.30× smaller than the five-bit baseline and 6.68× smaller than the initial lattice file. The unchanged value table occupies 63,244 bytes. These figures apply to the saved lattice. Qwen still computes the prefix and all other heads during the patch experiment.

## Why the first Fourier idea failed

Let $t$ be a symbol's **index in the sorted 192-word alphabet**, and let $k$ range from 0 to 31. If both roles use the same harmonic $f_t(k)=\exp(2\pi i t k /192)$, binding the first cue word $u$ to its successor $v$ gives

```math
f_u(k) f_v(k) = \exp(2\pi i (u+v)k/192).
```

Only the sum modulo 192 survives. For instance, (1, 4), (2, 3) and (4, 1) all give the same product. The second cue word still addresses the ring site, and the query supplies the first word for unbinding. A collision of product vectors alone need not cause an error. It creates particular ambiguity when several bindings occupy the same site.

## The selected rule

Write the index as $t=31b+a$ with $0\le a<31$. The successor and first cue word use different channel powers.

```math
V_t(k)=\exp\left(\frac{2\pi i}{31}(a k+b k^2)\right),\qquad
C_t(k)=\exp\left(\frac{2\pi i}{31}(a k^3+b k^4)\right).
```

All integer exponents are reduced modulo 31 before computing the complex exponential. Channel 31 repeats channel 0, preserving the existing 32-channel interface. The write at the site addressed by the **second** cue word still adds $V_v$ to one bank and $C_u V_v$ to the other. The query removes the cue phase by multiplying by its complex conjugate.

**Why products are distinct.** If two ordered pairs give equal products in every channel, the difference between the two exponent polynomials vanishes at all 31 residues modulo the prime 31. Its degree is at most four. A nonzero polynomial of degree at most four over this field has at most four roots. Thus every coefficient agrees modulo 31, fixing the four digits of both token indices. Channel zero also fixes any common phase factor. We independently counted the exact exponent vectors for all 36,864 pairs in the test suite.

This proves pair identity in isolation. Interference, noise and the two-entry decoder still limit recall when multiple writes are superposed.

### Other rules and controls

| Phase source | Distinct ordered products | Largest normalized value overlap | Standalone, out of 768 | Qwen, out of 768 |
|---|---:|---:|---:|---:|
| Stored phases | — | 0.622 | 767 | 457 |
| [Shared Fourier frequencies](results/qwen3_04/fourier.npz) | 192 | 0.955 | 569 | 391 |
| [Polynomial 31](results/qwen3_04/poly31.npz) | 36,864 | 0.205 | 768 | 459 |
| [Permutation 31](results/qwen3_04/perm31.npz) | 36,864 | 0.205 | 768 | 459 |
| [Cubic 37](results/qwen3_04/cubic37.npz) | 36,864 | 0.305 | 768 | 459 |
| [Regenerate using five-bit values and seed](results/qwen3_04/seeded.npz) | — | 0.617 | 768 | 459 |

Overlap is the maximum absolute complex inner product between different words divided by 32. Permutation 31 uses the same value polynomial as Polynomial 31 and evaluates the cue polynomial at $k^7\bmod 31$ in place of $k$ in the value formula. Cubic 37 uses $t=32b+a$, value exponent $ak+bk^2$ and cue exponent $ak^3+6bk^2$ modulo 37. The integer product count applies to the analytic laws. [Diagnostics](results/qwen3_04/models.json) include both banks.

The seeded control recomputes the original projection recipe at inference using the experiment seed and the available value table. With five-bit values the regenerated successor phases differ from the original. With [losslessly stored FP32 values](results/qwen3_04/seeded_lossless.npz), we verified byte-for-byte reconstruction of the original phase arrays in this NumPy environment. That larger control regenerates dense banks and was excluded from the fixed-five-bit comparison.

## Testing the replacement

We selected among the four analytic laws on the 384 validation examples of Experiment 02. We first prioritized preserving both standalone and full-vocabulary correct counts, then standalone hits, fewer changed Qwen predictions, Qwen hits and average target log probability. Polynomial 31 and Permutation 31 tied and the earlier entry won. The [selection](results/qwen3_04/plan.json) was frozen before evaluating the held-out sets.

Each sequence contains 128 tokens and two stored cue–successor bindings. The 192-word vocabulary is fixed and half of the groups share the last cue word. A group has four variants covering queries A and B before and after changing only A's stored successor. The ring starts empty on each input. We replace the four final-position writes at L16H14, L21H8, L3H10 and L24H6 and score Qwen's most likely next token across the full vocabulary. Layer and head indices start at zero.

| Evaluation | Queries | Ring, stored → law | Qwen, stored → law | Paired accuracy change, 95% interval |
|---|---:|---:|---:|---:|
| [Original test](results/qwen3_04/test.json) | 768 | 767 → 768 | 457 → 459 | +0.26 pp [−0.39, +1.04] |
| [Experiment 03 queries](results/qwen3_04/previous.json) | 4,096 | 4,092 → 4,093 | 2,322 → 2,334 | +0.29 pp [0.00, +0.61] |
| [New queries](results/qwen3_04/new.json) | 4,096 | 4,091 → 4,094 | 2,450 → 2,455 | +0.12 pp [−0.17, +0.42] |

The new set contains 1,024 groups with 2,048 new ordered cue addresses, disjoint from all earlier queries. Earlier distractors may contain those pairs. We resampled whole groups 5,000 times for the paired intervals. The reference predictions and saved log probabilities matched the earlier five-bit runs exactly on the overlapping splits.

**Individual outputs changed.** On the new set, the formula changed seven standalone choices and 93 full-model predictions. Qwen gained 21 correct and lost 16. The difference is consistent with small changes in either direction. The estimate of time since the write improved from 0.360 to 0.267 token mean absolute error. Per-head relative output differences from the stored-phase model ranged from 2.0% to 3.8%.

The pairwise absolute value-vector similarities under the selected rule had correlation −0.015 with the stored codebook. The copying behavior survived a substantial change in geometry. This supports an engineered addressing law for this task. It does not show that Qwen implements these polynomials or that a full language model would preserve its accuracy under this substitution.

### When more words share a site

On the original 384 shared-ending test queries we added unrelated bindings ending in the same word. The [stress test](results/qwen3_04/load.json) used the equivalent convolution form of the recurrence. The main accuracy runs above used the explicit token-by-token update.

| Entries at the queried site | Stored | Polynomial 31 | Cubic 37 |
|---:|---:|---:|---:|
| 2 | 383 | 384 | 384 |
| 4 | 305 | 310 | 322 |
| 6 | 195 | 207 | 212 |
| 10 | 78 | 84 | 115 |

All entries count correct words out of 384. Cubic 37 looks promising at heavier load, but these exploratory results reuse the original test examples. No candidate solved high-load interference.

## Run the saved model

Use NumPy with [phase_memory.py](phase_memory.py), [phase_rules.py](phase_rules.py) and [packed_values.py](packed_values.py) in the repository. The analytic model requires no Qwen checkpoint or original codebook for standalone inference.

```python
from phase_memory import Memory

m = Memory.load("results/qwen3_04/poly31.npz")
x = m.alphabet[:128].copy()
x[-2:] = x[40:42]
for successor in (m.alphabet[42], m.alphabet[128]):
    x[42] = successor
    word, writes, read = m.predict(x[None, :])
    assert word[0] == successor
    print(int(word[0]), writes.shape)
```

## Reproduce the comparison

Use the [Experiment 03 setup and inputs](EXPERIMENT_03.md#reproduce). The test uses the saved Q5 and lossless models, the Experiment 02 summary, `runs/qwen3_02/examples.npz` and `runs/qwen3_03/fresh.npz`. To regenerate the latter without rerunning the earlier GPU sweep, use the code below after preparing the Experiment 02 inputs.

```python
import numpy as np
from pathlib import Path
from fresh_bindings import fresh_bindings

old = dict(np.load("runs/qwen3_02/examples.npz", allow_pickle=False))
dst = Path("runs/qwen3_03/fresh.npz")
dst.parent.mkdir(parents=True, exist_ok=True)
if not dst.exists():
    np.savez(dst, **fresh_bindings(old, seed=7301, groups=1024))
```

The measured comparison used Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, bfloat16, batch size 32 and an RTX 5080. [The runner](experiment_phases.py) uses seed 4109 for the new probes. If checkpoint discovery is ambiguous, add `--model <snapshot-directory>`. The script checks the directory name against the recorded revision, so point it to the folder named `c1899de289a04d12100db370d81485cdf75e47ca`.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest -v
& $py -B -u experiment_phases.py --run runs/repeat04 --output results/repeat04
& $py -B view_phases.py --output results/repeat04
```

Open `results/repeat04/index.html` in a browser. The measured comparison took 213 seconds locally and saved about 53 MB of per-query evidence under the ignored run folder. No end-to-end inference speedup was measured.
