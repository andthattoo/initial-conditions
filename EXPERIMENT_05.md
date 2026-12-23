# Experiment 05 · Generating token values from a formula

**Can we remove the last large lookup table from the four-head memory and keep its accuracy?** We tried two objectives. One asks a formula to reconstruct the values in the table. The other asks a formula to help a frozen Qwen predict the word the lattice retrieved.

**We could replace the lookup and improve copying with learned Fourier coefficients.** A [13,124-byte value generator](results/qwen3_05/controls/lift2_48.npz) cut value storage by 79.25% and improved accuracy from 58.20% to 63.57% on 4,096 independent probes. A [32,100-byte generator](results/qwen3_05/task/lift_80.npz) reached 72.73%. Both change the head vectors substantially. Reconstructing the original vectors exactly required a much larger Fourier representation in our tests. We found no compact phase-like formula that predicts those values from word identifiers alone.

[Interactive results](results/qwen3_05/index.html) · [Task scores](results/qwen3_05/task/fresh.json) · [Matched controls](results/qwen3_05/controls/fresh.json) · [Reconstruction scores](results/qwen3_05/new.json) · [Exact check](results/qwen3_05/exact_fourier.json)

## What changes inside Qwen

We start with [Experiment 04's polynomial phase memory](results/qwen3_04/poly31.npz). A 192-site ring processes a 128-token sequence drawn from 192 single-token words. A two-word cue repeats at the end. Its earlier successor is the desired next token. Each address group has two cues, each with an original and an edited successor.

The phase rule, update law, alphabet, readout gains and offsets stay fixed. Only the function mapping a vocabulary index to four 128-dimensional value vectors changes. The same readout combines those vectors for the retrieved word, a competing word and context tokens. We insert its four outputs at the final position, before the attention output projection in L16H14, L21H8, L3H10 and L24H6. Qwen processes everything else. We score its most likely next token over the full vocabulary.

**Standalone recall happens before value synthesis.** It is identical by construction. A generator can ruin Qwen’s predictions without affecting which word the ring retrieves. Qwen’s accuracy measures the usefulness of the resulting writes. The value fit and changes in individual predictions measure fidelity.

## Results on independent addresses

We ranked task generators on 384 validation probes, choosing the smallest one with a gain of at least one percentage point and no loss in mean target log probability, plus the generator with the highest mean target log probability. Those choices were [saved](results/qwen3_05/task/plan.json) before running the independent probes. The deliberately small choice failed to maintain its validation performance on the original test. We also retained a separate half-width comparison suggested by validation, with three generators matched in size. These checks use the same fixed word inventory.

| Generator | Value bytes | Entire lattice file | Original correct | Independent correct | Accuracy | Change in points [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| [Stored Q5](results/qwen3_04/poly31.npz) | 63,244 | 75,364 | 459 | 2,384 | 58.20% | Reference |
| [32 pairs, blend, 2 bits](results/qwen3_05/task/lift2_32.npz) | 8,772 | 20,892 | 425 | 2,343 | 57.20% | −1.00 [−2.49, +0.49] |
| [48 pairs, projected values, 2 bits](results/qwen3_05/controls/norm2_48.npz) | 13,124 | 25,244 | 437 | 2,279 | 55.64% | −2.56 [−3.47, −1.68] |
| [48 pairs, gradient direction, 2 bits](results/qwen3_05/controls/grad2_48.npz) | 13,124 | 25,244 | 451 | 2,426 | 59.23% | +1.03 [−0.85, +2.86] |
| **[48 pairs, blend, 2 bits](results/qwen3_05/controls/lift2_48.npz)** | **13,124** | **25,244** | **472** | **2,604** | **63.57%** | **+5.37 [+3.91, +6.81]** |
| **[80 pairs, blend, 3 bits](results/qwen3_05/task/lift_80.npz)** | **32,100** | **44,220** | **565** | **2,979** | **72.73%** | **+14.53 [+12.94, +16.14]** |

The original test has 768 probes, including edited cases. The independent set has 4,096 probes in 1,024 groups, generated with seed 5319. Its 2,048 cue pairs are disjoint from all earlier query pairs in Experiments 02–05. Earlier filler pairs can reappear. Both the original test and the other large sets informed the research direction. We reserved this last set for the task objective and its matched controls. The matched comparison was chosen after the validation sweep, before seeing these independent scores.

The lattice retrieved 4,093 of 4,096 words before applying any value function. For Qwen the 48-pair blend improved accuracy by 7.93 percentage points over the matched projection alone and 4.35 over the matched gradient direction alone. Compared with Q5, it changed 1,060 top predictions, correcting 464 and breaking 244 formerly correct answers. The 80-pair blend corrected 710 and broke 115. Its gains cover both shared-ending cues (985 to 1,320 hits) and distinct-ending cues (1,399 to 1,659). Higher aggregate accuracy does not preserve every individual answer.

The 48-pair and 80-pair blends had mean value $R^2$ of −0.904 and −0.191 respectively. The training gradients helped us find useful directions in the frozen model even as the reconstruction error grew. These are learned replacements for a copy task. Their scores give no assurance of fidelity on other tasks.

Accuracy changes are paired against the unchanged Q5 memory on exactly the same examples. The intervals are percentile intervals from 5,000 bootstrap resamples of four-probe groups with seed 5111. They describe variation over queries for this fitted model and alphabet. They do not account for the model search or other training seeds.

### What the formula actually stores

For word index $t \in \{0,\dots,191\}$, let $f_j=1+(37j\bmod 95)$ with $j=0,\dots,p-1$. The feature vector concatenates $p$ cosine and $p$ sine components, each with factor $\sqrt{2/192}$. The task readout is

$$
\widehat V_h(t)=a_h\sqrt{\frac{2}{192}}\sum_{j=0}^{p-1}
\left[C_{jh}\cos\left(\frac{2\pi f_j t}{192}\right)
+S_{jh}\sin\left(\frac{2\pi f_j t}{192}\right)\right].
$$

Each coefficient is a vector of 128 numbers. Every word uses the same coefficients. [The evaluator](value_laws.py) generates requested rows in blocks of 32 real components without a persistent dense token table. A model file works without the source table, Qwen weights, gradients or saved examples.

For $b$-bit coefficients the fixed-stride payload has $36+4(2p\cdot128b/8+4p+2\cdot2^b)$ bytes. This counts both headers, four final gains, the packed codes, FP16 scales per real component per head and shared FP16 quantization levels per head. The full lattice adds 12,120 bytes, including the eight-byte phase rule, token IDs, gains, biases and file metadata. This excludes the runtime ring state, temporary working arrays, code and Qwen. The half-width law uses 49,152 learned scalar coefficients, each stored in two bits plus overhead. It is a learned spectral representation. The eight-byte method for generating phase identifiers has no equivalent here in our tests.

### Fitting the task objective

Write $\Phi$ for the matrix of features, $T_h$ for the Q5 values and $L_{iht}$ for the frozen weight of token $t$ in head $h$ on sequence $i$. The original write is $w_{ih}=b_{ih}+\sum_t L_{iht}T_h(t)$. For the word $r_i$ retrieved by the lattice, we compute one derivative on each of 1,536 training contexts using the frozen model's logits $z_i$ at the original writes.

$$
g_{ih}=\nabla_{w_{ih}}\left[z_i(r_i)-\log\sum_{v\ne r_i}\exp z_i(v)\right].
$$

The generator has two possible sources of direction per head,

$$
B_h=\Phi^\top T_h,\qquad
D_h=(L_h\Phi)^\top U_h,\qquad
U_{ih}=g_{ih}/\lVert g_{ih}\rVert_2.
$$

$D_h$ is the gradient in coefficient space after normalizing the per-example derivatives. At fixed Frobenius norm the linear objective $\langle D_h,C_h\rangle$ is maximized by a coefficient matrix parallel to $D_h$. This follows from Cauchy–Schwarz. With $n(X)=X/\lVert X\rVert_F$, we use

$$
C_h=s\lVert T_h\rVert_F\, n\left((1-\lambda)n(B_h)+\lambda n(D_h)\right).
$$

We quantize $C_h$ and compensate the component lost to quantization with a single gain $a_h=\lVert C_h\rVert_F^2/\langle C_h,Q(C_h)\rangle$. The [task sweep](task_values.py) tries 42 combinations of frequency count, amplitude, mix and precision. The [matched comparison](task_controls.py) fixes $p=48$, $s=1.5$ and $b=2$ while changing $\lambda$ among 0, 0.5 and 1. Even the gradient direction alone uses a norm and derivatives obtained at the original Q5 writes during fitting. No held-out target labels enter these derivatives.

## How well can a formula recover the original values?

The [first sweep](experiment_values.py) measured 42 alternatives on validation. The direct polynomial control uses the word index, head and channel to produce a cosine and stores four RMS scales. Another control fits Q5 values from the 64 real coordinates of the existing polynomial phase code. Fourier models keep low frequencies, a fixed stride or the highest-energy pairs across heads. For the latter we also pay one byte per selected frequency.

| Value generator | Value bytes | Mean value $R^2$ | Validation / 384 | Original / 768 | Seed 5110 / 4,096 | Seed 4109 / 4,096 |
|---|---:|---:|---:|---:|---:|---:|
| Stored Q5 | 63,244 | 1.000 | 214 | 459 | 2,327 | 2,455 |
| Direct polynomial cosine | 24 | −1.001 | 86 | 145 | — | — |
| Linear map from polynomial phases | 21,284 | 0.306 | 132 | 250 | — | — |
| Highest energy, 64 pairs, 4 bits | 34,020 | 0.589 | 203 | 446 | 2,278 | 2,405 |
| Fixed stride, 88 pairs, 4 bits | 46,628 | 0.905 | 218 | 453 | 2,305 | 2,445 |
| Highest energy, 95 pairs, 5 bits | 62,707 | 0.993 | 212 | 458 | 2,315 | 2,451 |
| Gradient calibration, 92 pairs, 4 bits | 48,740 | 0.956 | 214 | 460 | 2,300 | 2,439 |
| Gradient calibration, 64 pairs, 4 bits | 33,956 | 0.625 | 198 | 432 | 2,166 | 2,287 |
| All modes, 4 bits | 50,852 | 0.991 | 212 | 456 | — | — |
| All modes, FP64 | 786,436 | 1.000 | — | 459 | — | — |

A dash means no Qwen run for that combination. Seed 4109 is the Experiment 04 probe set. Seed 5110 excludes earlier query addresses and was new for the first sweep. The direct cosine and polynomial map controls were evaluated on validation and the original test only. The zero-value control, which leaves offsets active, scored 101/384 on validation. Value $R^2$ compares squared errors with the variance of the Q5 vectors per head and averages the four scores. Negative scores mean larger error than predicting each head’s mean vector.

For fidelity we required at least the baseline validation hit count, at most 5% changed predictions and at most 0.02 nat loss of mean target log probability. We kept the smallest passing law plus the closest candidate by mean absolute target log probability change overall and at up to 128 features. The selected 88-pair model changed 193 predictions on seed 5110, gained 34 correct answers and lost 56. The net change was −0.54 percentage points with a paired 95% interval of −1.03 to −0.05. The 95-pair model saved only 537 bytes and the interval included zero. That does not establish equivalence.

The [calibration follow-up](calibrate_values.py) tried 14 variants using the same training derivatives as above to **preserve** the original log odds to first order. After per-head RMS normalization, start with $C_0=\Phi^\top T$. For each sequence let $A_i$ be the concatenated outer products of the effective features $(L_h\Phi)_i$ and the gradients transformed into normalized coordinates. Let $r_i$ be the corresponding log-odds change needed to restore the part lost by projection. We solve

$$
\Delta C=A^\top(AA^\top+0.04\,\mathrm{diag}(AA^\top))^{-1}r.
$$

The implementation forms the Gram matrix directly, restores head scales and quantizes. The 92-pair candidate gained one correct answer on the 768 original cases. On seed 5110 it gained 20 and lost 47, with a paired 95% interval of −1.10 to −0.22 percentage points. The 64-pair candidate was the reduced-width fallback. This follow-up reused the first sweep's probes, so its scores are exploratory.

The [full Fourier check](exact_values.py) adds the constant and alternating components to all 95 pairs. Orthogonality gives $\Phi\Phi^\top T=T$. FP64 coefficients and FP32 output rounding recovered all 98,304 Q5 values bit for bit both row by row and in bulk. All four writes, top predictions and recorded log probabilities matched the baseline on the original test. It retains all degrees of freedom and uses 12.43 times the Q5 bytes. This is a check of the transform.

## Can we predict values for words absent from fitting?

The [symbol diagnostic](value_predictability.py) withholds 32 rows at a time in six folds, fits ridge regression on 160 rows, and uses training-only generalized cross-validation to choose the penalty. The reference is each training fold's mean. The [best average held-out score](results/qwen3_05/symbol_holdout.json) was $R^2=0.00576$ for a quadratic in word index. Eight Fourier pairs scored 0.00198, 32 pairs scored −0.00016 and both polynomial phase banks together scored −0.00018. The first 48 frequency pairs account for [50.8% of the energy](results/qwen3_05/energy.json) while using half the real coordinates.

These tests found little predictive structure in the index, token ID or phase features. They probe interpolation of a fixed, jointly constructed Q5 table. The upstream prototype fitting and quantization already used the complete alphabet. Success on new cues addresses a different question from generating unseen words, and no result here establishes general language modeling or recovery of Qwen’s native circuit.

## Practical cost

The 48-pair blend reduces the full saved lattice by 66.50%. The 80-pair blend reduces it by 41.32%. These savings cost CPU time in the current NumPy implementation.

| Payload | 1 row | 32 distinct rows | 192 distinct rows |
|---|---:|---:|---:|
| Q5 | 41.6 µs | 122.8 µs | 687.4 µs |
| 48-pair blend | 439.5 µs | 488.8 µs | 1,077.3 µs |
| 80-pair blend | 703.0 µs | 827.4 µs | 1,739.8 µs |

The [benchmark](bench_values.py) reports the [median time per call](results/qwen3_05/latency.json) over seven repeats of 30 calls after five warmups at one BLAS thread. It times requests to the loaded value generator alone. It excludes loading, ring evolution, the rest of the readout and Qwen. These are local timings, with other work possible on the machine. No end-to-end speedup was measured.

## Run the saved generator

From the repository root with Python and NumPy, the following example needs only a saved lattice.

~~~python
from phase_memory import Memory

m = Memory.load("results/qwen3_05/controls/lift2_48.npz")
x = m.alphabet[:128].copy()
x[-2:] = x[40:42]
for successor in (m.alphabet[42], m.alphabet[128]):
    x[42] = successor
    word, writes, _ = m.predict(x[None, :])
    assert word[0] == successor
    print(int(word[0]), writes.shape, m.table.nbytes)
~~~

## Reproduce the measurements

Follow [Experiment 04](EXPERIMENT_04.md#reproduce-the-comparison) through the default runs, keeping its default output directories. Required inputs are the saved Experiment 04 polynomial memory and plan, plus the local files *runs/qwen3_02/examples.npz*, *runs/qwen3_03/fresh.npz* and *runs/qwen3_04/new.npz*. Use Qwen/Qwen3-0.6B revision *c1899de289a04d12100db370d81485cdf75e47ca* in bfloat16. We used 32 examples per scoring batch and 12 per gradient batch. If needed, supply the local snapshot directory with the model option to each GPU script.

The commands below regenerate measurements under the default paths, replacing the corresponding outputs. The ignored runs directory contains individual predictions and training derivatives. The results directory contains model files, aggregate data, selection plans and the offline dashboard.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest
& $py -B -u experiment_values.py
& $py -B -u calibrate_values.py
& $py -B -u exact_values.py
& $py -B -u task_values.py
& $py -B -u task_controls.py
& $py -B -u bench_values.py
& $py -B view_values.py
~~~
