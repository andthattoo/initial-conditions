# Experiment 06 · Replacing an entire attention layer

**A single oscillator ring replaced all 16 attention heads and the output projection in Qwen3-0.6B layer 16 at every token position.** On a second set of unseen cues, the revised 563,696-byte module raised final copy accuracy from 58.69% to 94.14% and interior copy accuracy from 86.13% to 99.71%. Across all known transitions of those interior sequences it got 4,004 right versus 2,195 for intact Qwen. It was slower and changed many of Qwen's predictions.

[Interactive results](results/qwen3_06/index.html) · [Revised model](results/qwen3_06/onset.npz) · [First comparison](results/qwen3_06/fresh.json) · [Follow-up](results/qwen3_06/onset.json) · [Architecture audit](results/qwen3_06/audit.json)

## Scope

All inputs are controlled, unpadded 128-token sequences from the same 192 single-token words as [Experiment 02](EXPERIMENT_02.md). A two-word cue repeats and the task is to predict the word that followed its earlier occurrence. Scores use Qwen's full output vocabulary. We held out addresses and sequences. This experiment provides no evidence of preserved open-vocabulary language performance, general reasoning or long-context behavior. The implementation rejects unknown IDs and streams longer than 128 tokens.

We picked layer 16 before fitting because head 14 was the strongest copy head in the [original screening](EXPERIMENT_01.md). Layer and head numbers start at zero. The [replacement](layer_ring.py) removes the entire attention module from the live network. The original weights on disk stay unchanged. No outputs from the old attention code feed the new branch. All other layers retain their original attention, including the other three heads studied in Experiment 05. The layer-16 residual path, normalization and MLP also stay in place.

The branch receives raw token IDs via an input hook. One ring per sequence emits a shared 1,024-dimensional residual update at each position. This directly substitutes for the combined result of all 16 heads and their output projection. We did not attempt to reconstruct the 16 separate attention maps. All weights in the rest of Qwen stayed frozen.

## First comparison

We evaluated the original final-cue test, another 4,096 final cues and a new test with four interior queries per sequence. Each interior query falls in a different quarter of a 128-token row, at a varying position. Its answer occurs next in the input. All prediction positions are used only by the scorer, after the model computes its outputs. The [probe generator](interior_probes.py) uses different words for the four addresses. Later probes can see earlier answers. The final-cue tests include harder cases where two stored cues end with the same word.

| Attention condition | [Original / 768](results/qwen3_06/test.json) | [Fresh / 4,096](results/qwen3_06/fresh.json) | [Interior / 2,048](results/qwen3_06/interior.json) |
|---|---:|---:|---:|
| Intact Qwen | 478 | 2,400 | 1,783 |
| Zero branch at every position | 251 | 1,162 | 1,317 |
| [Distillation only](results/qwen3_06/distilled.npz) | 412 | 2,118 | 1,682 |
| **[Selected readout](results/qwen3_06/selected.npz)** | **736** | **3,983** | **2,044** |
| [Compact rank-128 readout](results/qwen3_06/compact.npz) | 736 | 3,960 | 2,045 |
| Selected without explicit match and successor | 254 | 1,324 | 1,415 |
| Selected without any ring features | 217 | 1,159 | 1,411 |

The selected model gained 1,615 correct final predictions and lost 32 against intact Qwen on the 4,096 fresh queries. The change was +38.65 percentage points with a paired 95% interval of +36.67 to +40.65. On 966 of 1,024 paired edits it got both the original and the changed successor right, up from 457. Removing the match and successor features took away most of the benefit. The full ablation also removes the continuous state features while keeping the fitted token and position terms.

### The error that final accuracy missed

[Scoring all 65,024 known next tokens](results/qwen3_06/dense.json) in the interior set reversed the first conclusion. Intact Qwen got 2,309 right, the selected model 2,276 and the compact model 2,276. The selected model's mean negative log probability rose from 9.904 to 10.121 nats. Its 2,044 correct interior answers concealed weaker predictions elsewhere.

The original decoder waits for both cue words. The first repeated word is already informative about the second word. The decoder also fired another 2,048 times outside the designated query positions. After an answer appears, the second cue word and that answer form yet another repeated pair. Extending the copy into a random distractor is a poor prediction.

## Follow-up with a causal change to the match rule

We kept **every rank-128 coefficient unchanged** and revised the timing of the readout in [onset_layer.py](onset_layer.py). If there is a confident two-word match, use it. Otherwise check the one-word memory for a likely successor. Suppress copying for the step after a confident two-word match. The rule has no access to the query schedule or the next input token. It uses one extra Boolean per sequence.

We designed this rule after inspecting the first results. We therefore tested on **another 1,536 disjoint addresses** after excluding all 12,608 earlier query addresses. The first set used seeds 6119 and 6128. This confirmation used 6233 and 6234. Each comparison below uses exactly the same examples across conditions.

| Model | Final queries / 1,024 | Interior queries / 2,048 |
|---|---:|---:|
| Intact Qwen | 601 (58.69%) | 1,764 (86.13%) |
| Compact, original rule | 997 (97.36%) | 2,040 (99.61%) |
| **Compact, revised rule** | **964 (94.14%)** | **2,042 (99.71%)** |

The revision cost 33 correct answers on final queries relative to the original compact rule. Both outperformed intact Qwen on these queries. The revised model corrected 375 and broke 12 of Qwen's final predictions, a gain of 35.45 points [31.54, 39.45]. On interior answers the gain was 13.57 points [11.67, 15.58]. Intervals resample intact address groups 5,000 times with seed 6117. Final groups contain four related examples. Interior groups contain two rows and four queries per row. The intervals cover query variation for fixed fitted models.

### Every scored transition on the new interior sequences

| Position predicting the next token | Count | Intact hits | Revised hits | Intact NLL | Revised NLL |
|---|---:|---:|---:|---:|---:|
| First repeated cue word | 2,048 | 425 | 1,957 | 5.950 | 0.315 |
| Second repeated cue word | 2,048 | 1,764 | 2,042 | 1.952 | 0.030 |
| Answer, predicting what follows it | 2,028 | 0 | 0 | 11.754 | 16.730 |
| Other positions | 58,900 | 6 | 5 | 10.277 | 10.248 |
| **All known transitions** | **65,024** | **2,195** | **4,004** | **9.924** | **9.816** |

All 128 positions receive lattice outputs. Each row has 127 known next tokens. Some final answers land in the last slot, where there is no recorded following word. The aggregate accuracy rose from 3.38% to 6.16%, a gain of 2.78 points [2.67, 2.89]. Most transitions are deliberately random. The gain comes from predicting repeated spans. The revised model still assigned less probability to the actual random token after an answer. Its top choice agreed with Qwen on 82.13% of all transitions. We did not preserve every token prediction or recover the native computation.

### Causality and decoding

[Verification code](check_layer.py) trimmed every interior input immediately before its answer. All 2,048 predictions agreed with the full pass in [the first test](results/qwen3_06/causality.json), and all 2,048 agreed in [the confirmation](results/qwen3_06/onset.json). Changing the suffix at nine cut points produced zero measured change in earlier lattice writes. Eight rows were also replayed one token at a time through the actual Qwen cache. The 32 query predictions matched the corresponding full passes for each model. The revised model's cached branch outputs had relative Euclidean error 0.00084 compared with the batched outputs. The exact checks cover the tested batches and prefixes.

## How we fit the shared ring

The [capture pass](collect_layer.py) saved the complete post-projection branch output at every one of 196,608 training positions, plus the gradient of the final correct word's log odds with respect to the branch output. Only 1,536 training rows entered fitting. The derivative uses the labeled training target. The ring must infer the successor itself at evaluation.

The 192 sites have two banks of 32 complex channels. The [polynomial phase law](phase_rules.py) gives value codes $v$ and cue codes $c$. For either bank $B$ we advance the field with periodic boundary conditions,

$$
B^-_{j,t}=0.999 e^{2\pi i/160}
\left[(1-2k)B_{j,t-1}+k(B_{j-1,t-1}+B_{j+1,t-1})\right],\quad k=0.0015.
$$

From the third token onward, the unbound bank at site $x_{t-1}$ receives $v(x_t)$. The second bank receives $v(x_t)\odot c(x_{t-2})$. At site $x_t$ we multiply the bound field by $\overline{c(x_{t-1})}$ and correlate it with the 192 candidate codes. A peak magnitude divided by 32 above 0.50 activates a candidate. The revised rule also uses the plain bank and the preceding match flag as described above.

The 1,165 readout features consist of four 192-way token indicators for the current token, two lags and the first token, 192 real oscillator measurements, 12 time features, one match indicator and 192 gated successor indicators. The learned coefficients include token-specific rows. This experiment uses a new readout and retains the phase dynamics from prior work. It does not impose the Fourier coefficient restriction from Experiment 05.

With design matrix $F$ and branch targets $Y$, [fit_layer.py](fit_layer.py) accumulates sufficient statistics in batches and solves

$$
G=F^\top F + 0.002\,\mathrm{diag}(F^\top F)+0.75I,\qquad W_0=G^{-1}F^\top Y.
$$

For each word, normalize each training log-odds gradient, sum over that word's examples and normalize the sum. Add a scaled copy of this direction to its successor row of $W_0$. One word had no labeled training example and received zero correction. The optional rank-$r$ reduction keeps the leading eigenvectors $V_r$ of $W^\top G W$ and stores $WV_r$ and $V_r^\top$ in FP16.

The [validation sweep](results/qwen3_06/plan.json) included eight gradient scales and five reduced ranks at the winning scale. We ranked models on 384 validation probes by correct count, mean log probability and then file size. The full readout at scale 24 got 382 right versus 224 for intact Qwen. Rank 128 got 381 and was the smallest eligible model within one percentage point of the winner. The pure regression model scored 202. Training for the task was essential to the result.

## Cost

| Component | Learned scalars | Bytes |
|---|---:|---:|
| Native attention, BF16 | 6,291,712 | 12,583,424 |
| Selected readout file | 1,192,960 | 2,389,232 |
| Revised rank-128 file | 280,192 | 563,696 |

The compact file is **22.32 times smaller than layer 16 attention**. Counting the rest of Qwen at BF16 this would save about **1.01% of total weight bytes**. The [audit](results/qwen3_06/audit.json) checked that the live model lost the query, key, value and output projections and both attention norms. The remaining 589,758,208 Qwen parameters stay in use. The ring holds its fixed coefficients as buffers. Its compact buffers, including generated phase banks, take 660,232 bytes in memory. The field consumes an additional 98,304 bytes per sequence, plus token history and the match flag. These figures exclude temporary arrays and other layers' caches.

The [runtime comparison](results/qwen3_06/latency.json) timed 32 rows of 128 tokens, one final logit vector per row, caching disabled. Median end-to-end prefill time on an RTX 5080 rose from **79.93 ms to 106.52 ms** over ten synchronized passes after three warmups. The current Python implementation iterates through the sequence. Smaller weights did not yield faster inference.

## Use the saved replacement

With the existing local Qwen environment and checkpoint, run this from the repository root. Loading installs the new module in memory for this process only. Use unpadded token IDs from the saved alphabet. Standard left-to-right cache continuation with a fixed batch is supported. Beam reordering, padded batches and other vocabularies were not evaluated.

~~~python
import torch
from collect_layer import checkpoint
from layer_ring import SharedRing, install

net = checkpoint()
ring = SharedRing.load("results/qwen3_06/onset.npz", net.device)
install(net, ring)
ids = ring.alphabet[:128].clone()
ids[-2:] = ids[40:42]
with torch.inference_mode():
    logits = net(ids[None], use_cache=False, logits_to_keep=1).logits
print("Predicted and expected IDs", logits[0, -1].argmax().item(), ids[42].item())
print("Replaced positions", ring.tokens)
~~~

## Reproduce

Use the [previous setup](EXPERIMENT_05.md#reproduce-the-measurements) and default local run paths. The old query exclusions require the Experiment 02 examples, Experiment 03 fresh probes, Experiment 04 new probes and both sets of new probes from Experiment 05. The scripts use the existing Qwen3-0.6B snapshot at revision *c1899de289a04d12100db370d81485cdf75e47ca*, BF16, with SDPA in the intact layers. The following commands regenerate the outputs under the default paths.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$py = '.venv/Scripts/python.exe'
& $py -B -m unittest
& $py -B -u collect_layer.py
& $py -B -u fit_layer.py
& $py -B -u validate_layer.py
& $py -B -u experiment_layer.py
& $py -B -u check_layer.py
& $py -B -u onset_layer.py
& $py -B -u bench_layer.py
& $py -B view_layer.py
~~~

[The main runner](experiment_layer.py) stores predictions by condition. The local runs directory also contains training activations, gradients, query inputs and dense scores. The results directory contains model files, aggregate data, the selection plan and an offline dashboard.
