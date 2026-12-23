# Experiment 02 · Four heads, one ring

**A small token-driven memory reproduced most of the copying accuracy lost when we removed four Qwen3-0.6B head outputs.** Replacing those outputs with the lattice raised accuracy from 13.4% to 59.5%. Intact Qwen scored 62.2%. Static associative memory reached 59.6%. This experiment supports a task-specific approximation to the four writes. It gives no evidence that oscillator coupling is necessary.

[Interactive results](results/qwen3_02/index.html) · [Saved NumPy model](results/qwen3_02/memory.npz) · [Measurements](results/qwen3_02/summary.json) · [Validation grid](results/qwen3_02/validation.json) · [Load test](results/qwen3_02/load.json)

## What transferred?

The [first experiment](EXPERIMENT_01.md) identified L16H14, L21H8, L3H10 and L24H6 by their attention to an earlier successor and tested their contribution to copying. All four indices are zero-based. The first experiment found no convincing affine decomposition of their outputs into spheres. Here we tested a separate idea. Can we **construct** a lattice from their measured value vectors and train it to substitute for their writes?

**Measured from Qwen.** We recorded the values at each position, the final queries and attention probabilities, the keys at two storage positions, and each 128-dimensional output immediately before the attention output projection. [trace_heads.py](trace_heads.py) matches the query head to the corresponding grouped key/value head and applies Qwen's rotary position embedding after query and key normalization. Explicit final-query replay differed from the recorded outputs by 0.17–0.19% in relative Euclidean norm per head.

**Designed for this test.** We supplied the ring topology, a two-word addressing rule, two banks of complex numbers, a rotation period, a damping coefficient, and a decoder for up to two entries at one site. The data determined token value prototypes, the fitted mapping to the four writes and the choice of channel count and neighbor coupling within a small grid. The site order follows sorted token IDs. It carries no inferred spatial meaning. The complex amplitudes can vary in length. This experiment does not identify a hidden Gilbert spin law.

## What was held out?

[bindings.py](bindings.py) made 672 groups of four 128-token inputs using the same alphabet of 192 single-token words for every role. Each group stored two distinct bindings. For example, an earlier fragment could contain **red lake → boat** and **blue lake → bird**. The final two words select one binding. The paired edit changes only the word *boat* at the earlier position. The four queries in each group cover both addresses before and after that one change. Half the groups share the last cue word. The others have distinct endings.

| Split | Groups | Sequences | Gaps between cue endings, in tokens |
|---|---:|---:|---|
| Train | 384 | 1,536 | 20, 32, 44, 68, 80, 92 |
| Validation | 96 | 384 | 24, 36, 48, 72, 84, 96 |
| Test | 192 | 768 | 28, 40, 52, 76, 88, 100 |

All 1,344 ordered cue pairs were distinct and reserved across splits. Distractors were drawn without replacement and accidental occurrences of reserved pairs were excluded. Individual words recur between splits. The controlled sequences were supplied to the model to isolate storage and retrieval. The lattice starts empty and sees only token IDs at inference. The labeled storage positions are used for diagnostics, interventions and scoring.

## How the lattice updates

Let $x_t$ be the current token's index in the alphabet. Each site $j$ has two banks $U_j$ and $Z_j$, each containing $d$ complex channels. For either bank $B$ we advance the state once per token by

```math
B_{j,t}^{-} = \rho e^{i\omega}
\left[(1-2\kappa)B_{j,t-1} + \kappa(B_{j-1,t-1}+B_{j+1,t-1})\right].
```

Indices wrap around the ring. At every step from the third token onward, add two impulses to site $j=x_{t-1}$.

```math
U_{j,t}=U_{j,t}^{-}+v(x_t),\qquad
Z_{j,t}=Z_{j,t}^{-}+c(x_{t-2})\odot v(x_t).
```

Every triple enters through the same rule. We compute $v$ by averaging each head's observed value per word over training positions after the first token, centering the resulting tables, balancing their headwise scales, taking paired Gaussian projections and normalizing each channel to unit magnitude. The independent random phase code $c$ represents the first word of the cue.

At the last token $T$, the query addresses site $x_T$. The first-word phase is removed and we recover a candidate successor by

```math
\hat a=\arg\max_a \left|v(a)^*\bigl(\overline{c(x_{T-1})}\odot Z_{x_T,T}\bigr)\right|.
```

The first bank estimates whether a second successor is present. We project out the first candidate, score the residual and solve for two complex amplitudes, accepting the second when its magnitude exceeds 0.45. Their phases estimate age since storage. The chosen period is 160 tokens, so the 128-token window avoids a full phase wrap. At longer horizons an angle alone cannot uniquely determine age.

[phase_memory.py](phase_memory.py) implements the step-by-step recurrence and a faster convolution for fitting. A unit impulse propagated around the ring gives the kernel at each age and distance. Superposition gives the same final state. We ran the actual recurrence for all 768 main test inputs. Its maximum absolute discrepancy from convolution at the queried site was $1.56\times10^{-6}$ or less.

### Fitting the head outputs

[extract_memory.py](extract_memory.py) fits a linear combination of training value prototypes for the retrieved token, a possible rival, both final cue tokens and the first token. The gains depend on estimated age and whether a second entry was detected. Four vector offsets per head provide an intercept and adjustments for age and collisions. Least squares targets the four pre-projection writes. Training uses no answer labels. For the static controls, a pseudoinverse removes redundant age columns. An initial run exposed a numerical failure there. The reported controls use the corrected solver and a regression test covers this case.

We selected by mean validation output R² across heads. We tried $d$ in 8, 16 and 32 and coupling in 0.0005, 0.0015 and 0.003. The selected coupled model used **32 channels per bank, 192 sites, coupling 0.0015, decay 0.999 and rotation $2\pi/160$ per token**. Validation R² was 0.49629. Uncoupled oscillators scored 0.49692. The coupled model was retained as the experimental condition.

The state has 12,288 complex64 numbers, or **96 KiB** per sequence, plus the first token and two recent token IDs. The 503,632-byte saved model includes 100,388 real float32 table and readout entries, 12,288 complex code entries, the alphabet and the law. This implementation updates the full ring each step. An exact two-word dictionary is simpler on this task, and we have no evidence of a speed or storage advantage over it.

## Results

The standalone score asks the memory to choose a word from its 192-token alphabet. In the full model test, we substitute the four predicted final-position vectors before their respective output projections. Qwen still computes the entire prefix and the rest of the network. The final answer is its highest-scoring token over the full model vocabulary. The hooks replace outputs for measurement and save no inference compute.

| Condition | Standalone recall | Correct inside Qwen | Shared final word inside Qwen |
|---|---:|---:|---:|
| Intact Qwen | — | 478/768 | 214/384 |
| Coupled lattice | 767/768 | **457/768** | 188/384 |
| Static memory | 768/768 | 458/768 | 191/384 |
| Uncoupled oscillators | 768/768 | 458/768 | 189/384 |
| Diffusion and damping without rotation | 767/768 | 457/768 | 189/384 |
| Retrieve using the last word alone | 576/768 | 412/768 | 145/384 |
| Exact two-word lookup | 768/768 | 458/768 | 189/384 |
| Training-mean outputs | — | 165/768 | 68/384 |
| Zeroed outputs | — | 103/768 | 39/384 |

The coupled replacement recovered 354 of the 375 correct predictions lost in aggregate after zeroing, a 94.4% recovery of the accuracy gap. It agreed with intact Qwen's top token on 622/768 inputs. The paired difference versus intact Qwen was −2.73 percentage points, with a 95% bootstrap interval of −6.12 to +0.52. Versus static memory it was −0.13 points, interval −0.91 to +0.65. We resampled 192 whole groups 5,000 times. These intervals describe variation between contexts for one fitted model and seed.

The phase age estimate had mean absolute error 0.29 token. Uncoupled oscillators were essentially exact in this window. The static model has no age signal and uses zero as a placeholder. Rotation carries timing information here, with little effect on task accuracy.

| Head | Attention to requested / competing successor when endings match | Output R² | Successor-change R² |
|---|---:|---:|---:|
| L16H14 | 67.9% / 20.3% | 0.447 | 0.734 |
| L21H8 | 31.9% / 11.8% | 0.679 | 0.739 |
| L3H10 | 48.6% / 37.0% | 0.476 | 0.693 |
| L24H6 | 14.5% / 2.4% | 0.425 | 0.489 |

Output R² measures the test error relative to predicting the training mean. Successor-change R² compares the predicted and observed A-query vector differences across paired inputs, using zero change as baseline. Mean R² was 0.507 and 0.663 respectively. The residual error matters even where top-token accuracy is similar.

## Does changing one stored value have the right effect?

For the lattice we replaced just the value impulse at A's storage step, leaving the input, all addresses and all later writes unchanged. The standalone memory returned the alternate A on **384/384** A queries and the correct B on **383/384** B queries. For Qwen, [storage_assay.py](storage_assay.py) exchanges the stored A key, value or both with the corresponding entry from the paired trace. It holds each final query and all other entries fixed, recomputes the four selected outputs and patches them into Qwen. This isolates those paths under frozen queries.

| Intervention inside Qwen | Original A, out of 384 | Alternate A, out of 384 | Correct B, out of 384 |
|---|---:|---:|---:|
| Intact Qwen | 231 | 0 | 247 |
| Qwen key exchange | 205 | 0 | 250 |
| Qwen value exchange | 71 | 11 | 252 |
| Qwen key and value exchange | 69 | 2 | 250 |
| Complete paired Qwen head outputs | 67 | 6 | 249 |
| Lattice before intervention | 229 | 0 | 228 |
| Lattice after one edited impulse | 69 | **0** | 230 |

The lattice edit weakened the original answer but **never made the alternate the top token inside Qwen**. The corresponding Qwen value exchange succeeded 11 times. Other paths still carried information from the original prefix. The four-head intervention was insufficient to control the model's answer.

For each group we measured how much the intervention reduced the log odds of the original versus alternate A, averaging both edit directions. The mean drop was 4.23 for the Qwen value exchange and 3.98 for the lattice edit. Across the 192 groups these effects correlated at **r = 0.742**, paired bootstrap interval 0.649 to 0.812, with mean absolute difference 1.31. This is partial agreement under intervention.

## When does it fail?

[memory_load.py](memory_load.py) adds unrelated bindings that end in the same word. It preserves the original two binding triples and both queries in the 96 shared-ending test groups. We reused the frozen models. Each column counts correct answers out of 384.

| Entries at the queried site | Exact lookup | Ring alone | Intact Qwen | Ring inside Qwen | Zeroed heads |
|---:|---:|---:|---:|---:|---:|
| 2 | 384 | 383 | 214 | 188 | 39 |
| 4 | 384 | 305 | 111 | 104 | 25 |
| 6 | 384 | 195 | 64 | 65 | 8 |
| 10 | 384 | 78 | 32 | 17 | 5 |

The superposed codes interfere under load. The readout explicitly models at most two entries, and the standalone search also loses accuracy. Exact lookup stays perfect. This follow-up reuses the same held-out groups and is exploratory.

The next useful test is to trace the additional paths carrying the original answer during a value edit. A stronger transfer should make the intended alternate win while protecting B on fresh contexts. The present system is restricted to a small alphabet, fixed-length copying and four final-position writes. Autonomous language generation remains untested.

## Run the saved memory

Only NumPy and [phase_memory.py](phase_memory.py) are needed for this example. The two-token query repeats positions 40 and 41. Changing the stored successor at position 42 changes the prediction.

```python
from phase_memory import Memory

m = Memory.load("results/qwen3_02/memory.npz")
x = m.alphabet[:128].copy()
x[-2:] = x[40:42]
for successor in (m.alphabet[42], m.alphabet[128]):
    x[42] = successor
    token, writes, read = m.predict(x[None, :])
    assert token[0] == successor
    print(int(token[0]), writes.shape)
```

## Reproduce the experiment

Use the [Experiment 01 environment](EXPERIMENT_01.md#reproduce-locally) with the same local checkpoint. The measured run used Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, seed 2027, batch size 32, bfloat16 on an RTX 5080. Scripts run offline. Supply `--model <snapshot-directory>` to the three model-using commands if automatic discovery is ambiguous.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest -v
& $py -B -u trace_heads.py --run runs/repeat02
& $py -B -u extract_memory.py --run runs/repeat02 --output results/repeat02
& $py -B -u memory_load.py --run runs/repeat02 --output results/repeat02
& $py -B view_memory.py --output results/repeat02
```

Open `results/repeat02/index.html` in a browser. The original run uses `runs/qwen3_02` and `results/qwen3_02`. Raw traces and patch arrays occupy about 411 MB in the ignored run folder. The capture took 10.3 seconds, fitting and screening 17.7 seconds and the main replacement runs 32.6 seconds. These timings exclude the load test and environment setup. The test suite checks the recurrence against convolution, paired inputs, singular static controls, causal value edits, serialization, and exact attention replay under a storage exchange.
