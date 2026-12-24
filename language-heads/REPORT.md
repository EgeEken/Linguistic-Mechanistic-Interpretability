# A shared head set with unequal effects on Turkish prediction

**Gaperon-1125-1B, preliminary natural-language experiment.** Patching the same four attention heads increased the probability of the target language's next token in English, French and Turkish. Removing them weakened context preference in all three. The striking difference came **after the first token**. Turkish prediction continued to deteriorate much more than English or French prediction.

[Executed analysis](Gaperon.ipynb) · [Hands-on replication](NOTEBOOK_PLAN.md) · [Papers](LITERATURE.md) · [Frozen protocol](PROTOCOL.md) · [Run and validation](RUN.md)

## What the model could do

I used ALMAnaCH's public 2,990B-token snapshot after the main endpoint required authentication. The published file identifiers match the named release, including the verified weights. There was no training or trigger experiment.

The [six development generations](AUDIT.md) included repetitive English and incoherent Turkish. I therefore tested local prediction. I used one adjacent sentence pair per FLORES-200 article, with 12 development and 32 discovery articles from dev, then 64 evaluation articles from devtest. Translations stayed together. The sampler excludes reused URLs, exact windows and exact continuations. All contexts have 16 tokens following BOS and end in the same period token. The next sentence starts with a distinct token in each translation.

For each first reference token, **context gain** is its log probability after the matching context minus the average after the other two aligned contexts. All three languages passed the frozen gate. Swapping the six-token reference with another article in the same language raised loss in all three, evidence of local fit. No translation or open-ended content preservation score was measured.

| Target | Positive context gain | Mean gain, nats | Six-token PPL | Swap penalty, nats/token |
|---|---:|---:|---:|---:|
| EN | 61/64 | 4.60 | 56.2 | 1.23 |
| FR | 62/64 | 3.69 | 19.6 | 0.56 |
| TR | 59/64 | 7.97 | 120.8 | 0.39 |

Turkish had the largest context advantage and the weakest absolute per-token prediction. Different tokenization and training exposure complicate PPL comparisons. A highly improbable token in the wrong language can produce a large gain.

## Causal tests

A [first-order screen](results/screen.csv) estimated the effect of replacing each head's period output with its target-language discovery mean. English and French shared three top-four heads. Only **L11H14** appeared in all three lists. The four highest mean scores were L11H14, L9H10, L13H13 and L11H12, zero-based. L9H10 is also the 1B example in the AACL paper's analysis of overlap. Our ranking used only natural contexts.

The held-out test replaced these four outputs jointly and recomputed downstream predictions in all six language directions. The primary contrast subtracts a patch on four randomly sampled heads with the same layer counts. All three lower bounds exceeded zero. Patching the selected heads with the recipient language's own mean produced only 0.009 nats on average [−0.017, 0.036].

| Target | Patch gain above controls, nats | Excess loss of context gain after zeroing, nats | Excess NLL at tokens 2–6, nats/token |
|---|---:|---:|---:|
| EN | 2.33 [2.05, 2.61] | 1.72 [1.52, 1.94] | 0.034 [0.010, 0.058] |
| FR | 2.86 [2.52, 3.22] | 1.47 [1.26, 1.70] | 0.019 [0.002, 0.036] |
| TR | 6.58 [5.15, 8.08] | 1.40 [0.93, 1.86] | 1.044 [0.853, 1.236] |

![Head effects and paired intervals](results/heads.png)

The zero intervention covered the period and next five input positions. In the [article measurements](results/articles.csv), zeroing made English and French first tokens more probable under other-language contexts by 1.59 and 1.51 nats on average. Their own-context log probabilities changed by −0.10 and +0.04. For Turkish the corresponding changes were +0.31 and −1.09. This descriptive breakdown suggests different reasons for the shrinking context advantage. Ordinary prediction costs argue against a purely language-selective interpretation. A joint patch cannot tell whether one head performs the same operation in all three languages.

## Sparse detection and intervention

At block 8, select one Gaperon-Scope JumpReLU feature per language by discovery firing-rate contrast. The joint edit subtracts the three active decoder contributions from the original period state and retains the reconstruction error. The control subtracts an equal-length random vector.

| Target | Feature | Held-out AUC | R², window / period | Excess context gain lost, nats |
|---|---:|---:|---:|---:|
| EN | 21818 | .801 | .631 / .138 | −0.101 [−0.233, 0.031] |
| FR | 59286 | .761 | .649 / .089 | −0.151 [−0.284, −0.025] |
| TR | 18837 | .992 | .504 / −.341 | +0.416 [0.186, 0.646] |

![Detection, reconstruction and matched feature edits](results/sae.png)

The Turkish detector worked even though reconstructing Turkish periods was worse than predicting their mean. The pooled edit estimate was 0.055 [−0.044, 0.148]. The French contrast points in the opposite direction to Turkish. These exploratory effects belong to a joint intervention. They do not assign causality to feature 18837. As in [LENS](../lens-replication/REPORT.md), successful detection coexists with weak final-position reconstruction.

## Limits and next step

[Intervals](results/summary.csv) use 5,000 paired bootstrap draws over 32 two-article blocks, preserving swapped pairs, languages and conditions. They condition on discovery and one layer-matched control set per article. Secondary results are descriptive. No adjustment for multiple exploratory comparisons. The fixed punctuation, distinct starting tokens and truncated context limit generalization. Pretraining overlap and translation discrepancies remain possible. No withheld triggers were sought. There was no designated authorized fixture for this pass.

All four heads occur **after** block 8, so their removal cannot change that earlier readout. On fresh articles, remove feature 18837 alone, then restore clean L11H14 or L9H10 outputs and compare recovery with matched heads. That directly tests the proposed link between a detector and a downstream component.
