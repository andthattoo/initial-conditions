# Experiment 01 · Can we recover oscillator sites from Qwen3-0.6B?

**We found a copying behavior we can intervene on. We did not recover a lattice.** None of 1,008 combinations of layer, signal, rank and site width passed the geometry checks on validation data. A follow-up using the full output of eight individual attention heads also produced zero passes in 48 trials. We therefore stopped before fitting interaction laws to Qwen.

Open the [interactive layer survey](results/qwen3_01/index.html) and [individual head survey](results/qwen3_01/heads/index.html) locally in a browser. Both work offline. The underlying [scores](results/qwen3_01/scores.csv), [run summary](results/qwen3_01/summary.json), [head scores](results/qwen3_01/heads/scores.csv) and [interventions](results/qwen3_01/heads/intervention.json) are also available.

## What the teacher can do

In a sequence of unrelated single-token words, we placed a cue followed by a known successor. We ended the sequence by repeating a suffix of the earlier context up through that cue. Can the model predict the earlier successor as its most likely next token across the full vocabulary?

On the original 160 copying sequences, Qwen got **1/80** right when only the last cue token repeated and **80/80** when six tokens repeated. The randomly initialized model got 0/160. Pooling the two conditions would hide an important difference in task difficulty.

### Follow-up intervention

We ranked the 448 attention heads by how much attention the final position paid to the earlier successor, averaged over 48 six-token training cases. The leading heads were **L16H14, L21H8, L3H10 and L24H6**, with mean attention of 97%, 86%, 82% and 60%. Layers and heads start at zero. For comparison we used L16H13, L21H11, L3H11 and L24H14, each close to the median attention in the corresponding layer.

We made six versions of each of the 32 held-out copying sequences, changing the length of the matching suffix while keeping the earlier context, gap, last token and target fixed. At the final position only, we zeroed selected heads' outputs just before the attention output projection. Each cell gives correct next tokens out of 32.

| Heads zeroed | 1 token | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| None | 0 | **24** | 32 | 32 | 32 | 32 |
| L16H14 | 0 | 21 | 31 | 31 | 32 | 32 |
| Leading four | 0 | **5** | 23 | 27 | 28 | 29 |
| Comparison four | 0 | **23** | 32 | 32 | 32 | 32 |

The leading four contributed most clearly at two tokens, where accuracy fell by 59.4 percentage points. Mean log probability of the correct token fell from −3.16 to −5.96, versus −3.45 for the four comparison heads. Long cues often still worked. These findings support a causal contribution to copying in these examples. They leave open how the information is stored, whether other heads compensate and whether a small dynamical system can reproduce the computation.

This follow-up is exploratory. It reuses test contexts from the first survey, with new suffix variants. Six measurements of one underlying pair are dependent. The comparison matches layer and head count, without matching activation magnitude or testing general language degradation.

## What went into the survey

We used the local Qwen/Qwen3-0.6B checkpoint at revision `c1899de289a04d12100db370d81485cdf75e47ca`, seed 1234, batch size 32 and bfloat16 inference. No weights were updated. The run covered **800 sequences × 128 positions = 102,400 input positions**.

| Source | Sequences | How tokens entered the model |
|---|---:|---|
| Prose, math and code | 160 each | 480 unique 32-token prompts, then 96 tokens sampled autoregressively per prompt |
| Random words | 160 | Fixed sequences of single-token distractors sampled without replacement |
| Copying | 160 | Fixed sequences containing the repeated cue and its earlier successor |

The 46,080 newly generated tokens used temperature 0.85 and top-50 sampling over the base vocabulary. We replayed the same token IDs causally through trained and freshly initialized Qwen. No perturbation supplied the autoregressive inputs. The later head intervention was a separate test of mechanism.

Each family contributed 96 training, 32 validation and 32 test sequences. Prompt templates and ordered cue–successor pairs were split by sequence. Copying gaps were 16, 52 and 88 tokens for training, 28, 64 and 100 for validation, and 40, 76 and 112 for test. We used positions 32 through 123 inclusive, so all future targets remained within the sequence. That gave 44,160 training, 14,720 validation and 14,720 test rows. Nearby rows can be correlated.

At all 28 layers, [collect.py](collect.py) recorded six signals. They were the block input before and after input RMSNorm, the concatenated attention outputs before `o_proj`, the MLP branch output, keys before key normalization and rotary encoding, and values. We stored a fixed 48-dimensional Gaussian projection of each signal in float16. Equal-width signals used the same projection across models and layers. [heads.py](heads.py) separately repeated the survey for the eight heads above using all 128 coordinates per head before rank reduction. In that CSV, `stream` encodes the layer and head, and `layer=0` is the single array slot.

## How we tested the geometry

If the observed coordinates are an invertible affine mixture of constant-radius sites, each site's squared radius yields a quadratic equation in the observed coordinates. Multiple sites should give multiple independent low-residual equations. Their quadratic parts should admit a positive definite combination and produce groups of repeated generalized eigenvalues. The [derivation in the project notes](README.md#extracting-the-lattice) explains why.

1. Fit a reduced-rank linear readout on training data. Whiten the inputs and retain directions ordered by singular value of their cross-covariance with the target. Each model's target was a fixed projection of its own final normalized hidden state, with 16 coordinates at the current position, eight one token later and eight four tokens later.
2. Test six (rank, site width) pairs per signal and layer, namely (8, 2), (8, 4), (9, 3), (12, 2), (12, 3) and (12, 4). For rank r and width d, fit r/d candidate equations from the lowest eigenvectors of the training quadratic feature Gram matrix. Features include the constant, linear terms, centered squares divided by √2 and distinct pair products.
3. Search for a positive definite combination of the quadratic parts, with at most 32 alternating projections. If one exists, estimate a center and try 64 combinations for separating eigenvalue groups. Scale each block by its training mean radius. We measure variation **before** any per-observation unit normalization.
4. Repeat with randomly initialized Qwen on identical inputs, Gaussian pairs drawn from the joint training mean and covariance of inputs and targets, and a time shuffle. The shuffle jointly permutes inputs and same-position readouts within each sequence after the prefix, then rebuilds future targets. It preserves same-position associations while disrupting chronological relationships.

[The screening code](survey.py) uses exploratory thresholds. A candidate needs a positive definite fit, a training singular-value ratio of at least 1.20 across the proposed nullspace boundary, minimum directional coverage of 0.10, and within-group eigenvalue spread no larger than the smallest between-group gap. Validation readout R² must be positive. Validation quadratic residual and RMS radius error must each be at most 0.10. The residual must also be at most 75% of the smaller corresponding Gaussian and random-network residuals. The shuffle tests temporal information separately. These thresholds are practical diagnostics without a statistical significance interpretation.

### Where the fits failed

Of 1,008 Qwen candidates, 38 yielded positive definite fits, comprising 34 two-dimensional, two three-dimensional and two four-dimensional site hypotheses. Of the 970 unsuccessful searches, 257 had a numerical certificate excluding a positive definite form within the estimated span. The other 713 searches were inconclusive. The shuffle produced 30 fits, the Gaussian and randomly initialized controls zero each.

| Independent checks among the 38 fits | Best observed | Required |
|---|---:|---:|
| Training singular-value ratio | 1.178 | ≥ 1.20 |
| Validation quadratic residual | 0.218 | ≤ 0.10 |
| Validation RMS radius error | 0.221 | ≤ 0.10 |
| Within-group spread versus between-group gap | Smallest spread 0.389, largest gap 0.063 | Spread ≤ gap |

Each row takes its best value independently. Even across all 1,008 candidates the lowest validation quadratic residual was 0.151. All 48 individual-head hypotheses failed the positive definite search. No candidate advanced to confirmation or a Qwen dynamics fit. [dynamics.py](dynamics.py) has synthetic tests only in this experiment.

### How much did temporal ordering matter?

These are descriptive test medians across the 168 layer–signal combinations at rank nine. R² compares squared error with a training-mean baseline. The three horizons use different probe coordinates. The residual measures the mean squared value of the fitted quadratic equations, with a standard Gaussian reference near one.

| Source | Current R² | One step R² | Four steps R² | Quadratic residual |
|---|---:|---:|---:|---:|
| Qwen | 0.201 | 0.117 | 0.116 | 0.327 |
| Time shuffle | 0.201 | 0.104 | 0.109 | 0.327 |
| Random initialization | −0.029 | −0.049 | −0.018 | 0.445 |
| Matched Gaussian | 0.238 | 0.155 | 0.163 | 0.999 |

The lower quadratic residual persisted after shuffling. It can reflect static non-Gaussian structure. The small gain in future readout over the shuffle needs replication. A shared prompt or workload can still make shuffled positions predictable. These scores measure a linear relationship to hidden-state projections. They cannot establish next-token accuracy, autonomous dynamics or circuit transfer.

## What to try next

Keep Qwen and focus on the four copying heads. On fresh cue–successor pairs, vary the successor alone and track the resulting changes in keys, values and head outputs from storage to retrieval. Test whether a small state can reproduce those changes on unseen gaps, alongside a direct associative-memory baseline. The current projections could discard a task-specific state. One seed, short sequences, low ranks and a global affine site model leave nonlinear and distributed alternatives open. Longer traces would be needed for 128- or 512-step rollouts.

## Reproduce locally

The measured capture took 50.2 seconds on an RTX 5080 with **1,729 MiB peak PyTorch allocation**. The main CPU survey took 50.2 seconds. These timings exclude environment setup and the individual-head follow-up. The allocation excludes memory outside PyTorch's allocator. Raw arrays for both surveys occupied 3.78 GB under the ignored `runs/` directory.

Use Python 3.12 and a CUDA-capable GPU for this configuration. The commands below use PowerShell and uv. The scripts use an existing local checkpoint with `config.json`, `model.safetensors` and `tokenizer.json` in the same directory. With a single snapshot in the Hugging Face cache, discovery is automatic. Otherwise supply the same `--model <snapshot-directory>` to both `collect.py` and `heads.py`. Use a fresh run name for each capture.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe --torch-backend cu128 -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest -v
& $py -B -u collect.py --run runs/repeat
& $py -B -u heads.py --run runs/repeat --output results/repeat/heads
& $py -B -u survey.py --run runs/repeat --output results/repeat
```

Running the main survey last embeds the intervention table in the main report. To reanalyze the saved local experiment without rerunning Qwen, use the commands below. Floating-point details, sampling and selected bases can vary with hardware and libraries.

```powershell
& .venv/Scripts/python.exe -B -u survey.py --run runs/qwen3_01/individual_heads --output results/qwen3_01/heads --workers 2
& .venv/Scripts/python.exe -B -u survey.py --run runs/qwen3_01 --output results/qwen3_01
```
