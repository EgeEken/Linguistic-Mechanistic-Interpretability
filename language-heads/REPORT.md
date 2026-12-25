# Turkish prediction depends on a combination of attention heads

## Baseline update · 25 December 2026

**Pause the proposed circuit follow-up.** In a separate baseline audit Gaperon scored 34/60 on Turkish grammar and 25/60 on contextual fit. Qwen3-1.7B-Base scored 49/60 and 36/60. Only four grammar pairs changed correctly in both directions for Gaperon, all involving case. Repetition and incoherence were visible in the generated text. Native ratings remain pending. The effects below measure teacher-forced token prediction and cannot by themselves establish Turkish comprehension.

[Blind continuations](competence/README.md) · [Full baseline results and limitations](competence/RESULTS.md) · [Executed audit](Competence.ipynb) · [Comparison figure](competence/choices.png)

## Previous intervention study

**Gaperon-1125-1B · natural-language follow-up · 25 December 2026**

On 64 fresh aligned articles, removing the same four heads damaged ongoing Turkish prediction much more than English or French prediction. The difference persisted at earlier context positions and under controls for baseline difficulty. **L11H12 and L11H14 were more damaging together than their separate effects suggest.** L9H10 increased that cost further. This is the best lead for a hands-on notebook.

The sparse feature tells a narrower story. At the final period, feature 18837 perfectly separated the Turkish windows in this sample. Its removal reduced the probability of the first Turkish token. Restoring the four heads did not reliably reverse that reduction. The detector and the repeated prediction effect do not yet form a demonstrated causal pathway.

[Executed analysis](Followup.ipynb) · [Paired estimates](followup/estimates.csv) · [Experimental protocol](FOLLOW_PROTOCOL.md) · [Notebook plan](NOTEBOOK_PLAN.md) · [Reproduction](RUN.md) · [Pilot](PILOT.md)

## What is actually being measured?

Consider the observation “Kedi eve geri geldi.” followed by “Sonra …”. At the period, Gaperon predicts the first token of the next sentence. On the next pass it gets the **true** first token and predicts the second. We repeat for six tokens, even when the previous prediction was poor. This is teacher forcing. The [examples](followup/examples.csv) illustrate feature activity. All reported article effects use natural FLORES-200 continuations.

For observed token $y$ and input $x$, the language model's negative log likelihood is $-\log p(y\mid x)$. An increase of one nat means the geometric mean probability assigned to the reference falls to about 37% of its former value. This loss belongs to **Gaperon**. The sparse autoencoder (SAE) reads an internal state. Gaperon does not normally use it to predict words.

```mermaid
flowchart TD
    A["Context and correct earlier tokens"] --> B["Gaperon blocks 0–8"]
    B --> C["Residual after block 8"]
    C --> D["Blocks 9–15"]
    C --> E["Scope encoder"]
    E --> F["Activation × decoder vector"]
    F -. "Only in the feature test, subtract here" .-> D
    D --> G["Next-token probabilities"]
    G --> H["Loss of the observed token"]
    I["Zero or restore selected head outputs"] -. "Intervene in blocks 9, 11 and 13" .-> D
```

Indices start at zero. Each of the 16 blocks has 32 query heads, with 64 values per head and eight shared key/value heads. The interventions select 64-value slices **before** the attention output projection. All downstream layers recompute normally. The four selected heads and all feature IDs come from [the previous study](PILOT.md).

| Question | Measurement | Reading a positive value |
|---|---|---|
| Does the context language help? | First-token gain $G$, matching context log probability minus the average under the other two aligned contexts | The matching context helps the exact same reference token |
| Does removal change prediction? | Edited minus clean NLL | The reference is less probable under the edit |
| Is the selected set unusual? | Its NLL minus the mean NLL from four matched random sets | The selected heads matter more than layer-matched heads |
| Is the feature discriminative? | One-vs-rest AUROC at a fixed token position | .5 is chance ranking and 1 is perfect ranking |
| Do heads restore lost prediction? | Log probability after restoration minus log probability under the feature edit | Restoring clean outputs helps, subject to comparison with control restorations |

### Independent test

The [decision record](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/commit/a227793a1aa8a4a68667db404280f262ef78ea6e) was committed before new evaluation inference. We used the same verified BF16 checkpoint and FP32 block-8 JumpReLU SAE. We did not refit a probe, tune the model or search for triggers. Each of 64 new articles contributes English, French and Turkish. We excluded all dev URLs and the previous 64 devtest articles. Only one adjacent sentence pair was kept per article. The context ends in the same period token (13) in each language. We doubled the window from 16 to 32 context tokens and allowed first-token ties. Five triplets included a tie. Length is in tokens, so the amount of visible text can differ across languages.

The sole primary outcome is excess NLL at predictions 2–6 after removing the four heads at the period and next five input positions. The two primary contrasts compare Turkish with English and French within each article. We use 10,000 paired article bootstrap draws, 97.5% intervals for the two primary contrasts and descriptive 95% intervals elsewhere. The Bonferroni adjustment targets 95% coverage across the two primary contrasts. Control sets are disjoint within each article and have one head at block 9, two at block 11 and one at block 13. We pair them across languages. Intervals condition on those draws and on the pilot selection. Secondary endpoints, including individual head ranks, are exploratory.

The first-token gate required positive mean gain and a positive gain on at least 60% of articles for each language. The observed counts were 62/64 EN, 62/64 FR and 58/64 TR. Clean six-token NLL averaged 3.67, 2.78 and 4.84 nats/token respectively. This establishes local context sensitivity. It cannot certify fluent generation or translation quality, as the original [generation audit](AUDIT.md) illustrates.

## 1. The Turkish difference replicates

**Confirmed under the frozen comparison.** On predictions 2–6, Turkish lost 0.808 nats/token more than English [0.606, 0.999] and 0.801 more than French [0.603, 0.989]. These are paired 97.5% intervals. The Turkish effect exceeded the English effect in 57/64 articles and the French effect in 56/64. It was smaller than the pilot estimate, which used different articles, a shorter context and a more selective first-token filter.

| Effect on reference tokens 2–6 | English | French | Turkish |
|---|---:|---:|---:|
| Four heads removed, relative to clean | +0.009 | +0.018 | +0.822 |
| Average random set, relative to clean | +0.006 | +0.007 | +0.011 |
| **Selected minus random** | **+0.003** | **+0.011** | **+0.811** |
| Selected minus random, 95% interval | [−0.016, 0.023] | [−0.006, 0.029] | [0.642, 0.976] |

The model assigned the actual Turkish tokens about **44% of their clean geometric mean probability** after the four ablations. The effect belongs to these four heads in this model and task. It does not show that Turkish processing in general uses fewer heads.

![Individual and joint effects](followup/individual.png)

## 2. Three heads account for almost the entire joint effect

**Exploratory.** The Turkish joint cost exceeded the sum of singleton costs by **0.518 nats/token** [0.438, 0.601]. The corresponding differences were +0.002 in English and −0.009 in French, both intervals spanning zero. Measuring one head at a time would miss much of the Turkish dependence.

| Head | EN alone | FR alone | TR alone | TR average across orders | TR removed last |
|---|---:|---:|---:|---:|---:|
| L9H10 | −0.001 | −0.004 | 0.056 | 0.172 | 0.327 |
| L11H12 | 0.006 | 0.009 | 0.051 | 0.231 | 0.447 |
| L11H14 | 0.005 | 0.013 | 0.186 | 0.410 | 0.673 |
| L13H13 | −0.003 | 0.009 | 0.012 | 0.009 | 0.003 |

All entries are changes in nats/token. “Removed last” compares all four absent to the other three absent. The order average assigns each head its mean marginal cost across 24 orders. It sums to the joint effect by construction.

![All Turkish subsets and interaction contrasts](followup/subsets.png)

[All 16 Turkish subsets](followup/subsets.csv) locate the strongest interaction in **L11H12 × L11H14**. With the other two heads intact, removing the pair cost 0.489, versus 0.236 from adding their individual costs. Averaging the second difference over backgrounds gives +0.310 [0.263, 0.358]. Removing L9H10 as well cost 0.820 [0.647, 0.986]. Removing L13H13 last added only 0.003 [−0.012, 0.018].

The two block-11 heads compute in parallel. One cannot read the other's output within the same attention operation. The nonlinearity can arise when their outputs combine, in later layers or in the log-probability transformation itself. The result motivates output-level and downstream tests of compensation. It does not establish a direct connection between the two heads.

## 3. The effect continues beyond the period

| Intervention | EN | FR | TR |
|---|---:|---:|---:|
| Period only | +0.002 | +0.004 | +0.008 |
| Subsequent inputs only | +0.003 | +0.021 | +0.677 |
| Period and subsequent inputs | +0.009 | +0.018 | +0.822 |
| Norm-matched attention noise | +0.002 | +0.008 | +0.129 |

The table shows mean loss increases on tokens 2–6 relative to clean. In Turkish the period-only interval [−0.003, 0.020] includes zero. Removing the heads only at subsequent inputs cost 0.677 [0.529, 0.820]. Each step received the correct previous tokens, preventing a mistaken first generation from cascading through the passage.

The four heads also influence **first-token context preference**. Zeroing reduced the matching-language advantage by 1.36 nats in English, 1.63 in French and 0.85 in Turkish. Yet the cost on the matching first token itself was only +0.092, −0.017 and +0.663 respectively. Much of the English and French contrast therefore reflects changed probabilities under other-language contexts. The first-token contrast measures sensitivity to context language, not an explicit decision to switch languages.

![Timing and paired sensitivity analyses](followup/comparisons.png)

## 4. How much can ordinary vulnerability explain?

Clean prediction was weaker in Turkish. Mean loss on tokens 2–6 was 4.522 nats/token, compared with 3.302 in English and 2.439 in French. Tokenization differs, so these numbers alone cannot rank fluency. We asked if the asymmetry survived when we compared tokens with similar clean losses and when we changed where or how we perturbed the model.

| Paired difference in cost, nats/token [95% interval] | TR minus EN | TR minus FR |
|---|---:|---:|
| Random head sets vs clean | 0.005 [−0.008, 0.019] | 0.004 [−0.008, 0.015] |
| Norm-matched attention noise vs clean | 0.127 [0.070, 0.182] | 0.120 [0.067, 0.175] |
| Selected heads vs norm-matched noise | 0.687 [0.500, 0.869] | 0.684 [0.503, 0.859] |
| Selected vs random, earlier window | 0.759 [0.632, 0.887] | 0.761 [0.638, 0.883] |
| Selected vs random, matched difficulty | 1.045 [0.675, 1.431] | 0.942 [0.610, 1.257] |
| Selected vs random, adjusted regression | 0.854 [0.679, 1.031] | 0.866 [0.693, 1.037] |

**General sensitivity contributes.** Random direction noise with the norm of the selected heads' clean projected output at each affected layer and position hurt Turkish more. The selected ablation still produced a much larger gap. Noise controls for perturbation size within a run. It does not match direction, covariance or the exact change at downstream layers. The four layer-matched draws produced small Turkish mean costs ranging from −0.005 to +0.025.

**The final period is unnecessary for this effect.** We repeated the six-position intervention at context inputs 20–25, before the final period. Turkish excess cost was 0.745 [0.617, 0.872]. Excluding scores at punctuation-only input pieces gave 0.738 [0.620, 0.854]. This excludes a simple explanation based on editing the final period. The earlier windows still include preceding punctuation and can cross sentence boundaries.

**Difficulty and tokenization.** We matched each Turkish target to the closest English or French target within the same article, allowing reuse and a clean loss difference up to 0.5 nat. Only 114 of 320 Turkish targets had English matches across 55 articles, and 113 had French matches across 58. We averaged within each supported article. The second check used all 960 target observations, article fixed effects, prediction position, clean loss and its square, log(1 + pooled dev token count), decoded length, ASCII and leading space. We refit on each paired bootstrap draw. These exploratory controls have limited overlap and a model-dependent difficulty measure.

On 133 Turkish pieces starting with a space, excess loss averaged 0.583 [0.331, 0.840]. On the other 187 it averaged 0.974 [0.730, 1.216]. Among 300 Turkish targets seen in FLORES dev it was 0.884, versus −0.277 [−0.982, 0.474] on 20 unseen targets. The effect extends to pieces seen in development. Whitespace is an imperfect word boundary and the dev count is a weak proxy for pretraining frequency. Testing morphological segments against word-aligned targets is worthwhile.

**Concentration remains an open question.** A small set matters unusually much in Turkish. The English and French results fit either more redundancy or reliance on different components. The all-subset analysis covered only Turkish and only these heads. A symmetric search with the same discovery budget per language and independent validation would distinguish these accounts better.

## 5. A Turkish detector with a very narrow operating range

**Detection.** At the final period, feature 18837 fired in all 64 Turkish contexts and none of the 128 English and French contexts. AUROC was 1.000, compared with .992 in the pilot. An article bootstrap cannot produce a failure that was never observed. The resulting [1, 1] interval is not a guarantee of population performance.

Its behavior depends sharply on the current token. At inputs 1–31 it fired 23 times. All 23 were Turkish occurrences of period token 13. It fired on 23/33 such earlier Turkish periods and on none of the 1,951 other Turkish inputs in this range. It never fired at the next five Turkish inputs. Calling it a general token-level Turkish classifier would miss that restriction.

![Feature activity by position, illustrative examples and edits](followup/positions.png)

### Token, script and context checks

Replacing the final period with a comma or question mark eliminated every Turkish hit. Folding ç, ğ, ı, ö, ş, ü and their uppercase forms to plain letters preserved all 64 hits. Mean activation changed by +0.104 [−0.031, 0.241]. Folding also changed mean length from 32 to 36.23 tokens. Replacing the token just before the period with **ş** or **s** left all Turkish contexts active and all other contexts inactive. The paired Turkish magnitude difference was +0.005 [−0.058, 0.060].

Short [authored probes](followup/examples.csv) show where this description breaks down. “Kedi eve geri geldi.” activated 18837 at 2.71, while “Kedi eve geri geldi!” did not. “Bugün yağmur yağıyor.” scored 2.81 and “Bugun yagmur yagiyor.” scored zero. “The next train stops in İzmir.” also scored zero. Long contexts may offer redundant cues that a short one lacks. The best current label is **Turkish context at a period**. Further tests should vary punctuation naturally, distinguish sentence endings from decimal points and add languages with related spelling. Artificial edits can produce unusual text.

### The English and French readouts did not transfer well

At 32 tokens, English feature 21818 had AUROC 0.531 [0.508, 0.562] and French feature 59286 had 0.508 [0.500, 0.523]. Removing them changed mean first-token loss by −0.017 and +0.001 nats respectively. Their low coverage makes these weak tests of dependence on English or French features.

We followed up on [24 different development articles](followup/length.csv), holding the final 16 tokens fixed. With 16 then 32 context tokens, own-language period firings fell from 14 to 2 for English and 16 to 0 for French. Turkish stayed at 24 of 24. This **post hoc** check shows that the English and French readouts depend on the input setup. Adding earlier text also changes the position relative to BOS. It cannot isolate a positional mechanism.

### Removing 18837 alone

We subtracted its active decoder contribution at the period from the original state. This preserves the reconstruction error and avoids replacing the full state with a poor reconstruction. The [pilot](PILOT.md) measured centered Turkish reconstruction R² of −.341 at the period using this SAE. The follow-up tests an edit along a learned direction. It does not assume the SAE perfectly decomposes the model.

| Turkish first prediction | NLL increase vs clean [95% interval] |
|---|---:|
| Remove 18837 | 0.402 [0.222, 0.598] |
| Equal-length isotropic direction | 0.003 [−0.039, 0.045] |
| Closest active feature by contribution norm | 0.030 [−0.093, 0.164] |
| Second closest | 0.343 [0.151, 0.562] |
| Closest, scaled to target norm | 0.049 [−0.093, 0.199] |
| Second, scaled to target norm | 0.110 [0.005, 0.245] |

The target token's raw logit fell by 1.280 [1.062, 1.517]. The model assigned it about 67% of its clean geometric mean probability. The feature cost exceeded the mean of both natural matches by 0.215 [0.051, 0.389] and their rescaled versions by 0.322 [0.206, 0.452]. Matches existed at all 64 sites but their applied norms averaged 16.5 and 34.9 against 21.0 for 18837. The second match also had a substantial effect. These controls do not establish uniqueness.

**The effect did not persist.** Loss at predictions 2–6 rose by 0.005 nats/token [−0.006, 0.016]. Extending the same feature removal to all six inputs yielded the same result because the feature was inactive after the period. Removing a cue at a single boundary cannot account for the large repeated prediction cost by itself.

## 6. The head restoration test does not establish mediation

We remove feature 18837 at the Turkish period, then restore clean head outputs while leaving that upstream edit in place. The question is whether restoring these particular heads helps more than restoring matched ones. This run compares **one-position calls to one-position calls**. The clean and edited scores therefore differ slightly from the six-position analysis.

| Restored | Relative vector change, selected / matched | Recovery over matched restores, nats [95% interval] |
|---|---:|---:|
| L9H10 | .535 / .396 | +.039 [−.020, .102] |
| L11H12 | .162 / .280 | +.002 [−.013, .016] |
| L11H14 | .086 / .276 | +.013 [−.011, .050] |
| L13H13 | .155 / .238 | −.007 [−.013, −.001] |
| All four | — | **+.029 [−.032, .091]** |

Relative change is the norm of the change in the pre-projection head vector divided by its clean norm, averaged across articles. L9H10 moved substantially. Its restoration effect remained uncertain. The small negative L13H13 contrast is exploratory and does not establish inhibition.

The upstream edit cost 0.402 nats [0.222, 0.598]. Joint restoration recovered 0.032 [−0.034, 0.101] before control subtraction, about 8% of the mean loss. Matched restoration recovered 0.003. **The prespecified pathway criterion failed.** A small contribution is plausible. Unedited residual paths, MLPs, other heads or interactions with altered downstream states could carry the effect. Restoring clean vectors into an edited state can also create a mismatch. This experiment tests a particular intervention at one position. It cannot exclude all forms of mediation.

![Feature ablation, head response and recovery](followup/recovery.png)

## How the evidence relates to prior work

| Prior evidence | What changes here |
|---|---|
| [Lasnier et al., AACL](https://aclanthology.org/2026.aacl-short.45/) identify overlapping head sets by mean patching and study L9H10 in Gaperon 1B. | Our natural-language discovery independently retained L9H10. It changes English and French context preference and contributes to Turkish prediction in combinations. Discovery by first-token patching missed how strongly singleton costs depend on the other heads. This is an extension with different languages and evaluation windows. |
| [Kulumba et al., EMNLP](https://aclanthology.org/2026.emnlp-main.2664/) trace a triggered transition through an intermediate state on 8B. | Their work separates a readable language direction from the path that carries a signal. Here a language-readable state and a strong downstream response still fail the matched restoration criterion. Our data cannot test their trigger mechanism or latent geometry. |
| [Antoun et al., Findings](https://aclanthology.org/2026.findings-emnlp.2418/) distinguish detection from intervention and check reconstruction fidelity. | Feature 18837 has a measurable first-token effect. The time course and recovery test constrain what that effect can explain. We preserve reconstruction error instead of replacing the residual with the decoded sum. |
| [Lasnier et al., ICML](https://proceedings.mlr.press/v306/lasnier26a.html) separate target-language identification from sentence equivalence in translation. | We separate local language preference from ordinary reference-token prediction. Neither measures translation equivalence. There is no source-to-target generation test here. |
| [LENS replication](../lens-replication/REPORT.md) found near-perfect discrimination, including Qwen feature 11863, yet shared-direction correspondence did not clearly exceed orthogonal controls. | The stronger control again changes the interpretation. A language feature can affect predictions without establishing a particular downstream path. Qwen and Gaperon use different checkpoints, positions and dictionaries. No feature IDs or activation states transfer. |

See the [paper notes](LITERATURE.md) for the original methods and their limits.

## Remaining uncertainty and next decision

The observations are conditional on one bilingual base checkpoint, three languages, short windows, one corpus and one pilot-selected set. Model pretraining overlap is unknown. Aligned sentences can differ in syntax and token boundaries. Window truncation may cut a word. We condition on a period and score only six reference tokens. No training-distribution cause, language-wide capacity estimate, model-independent Turkish result or triggered behavior follows.

**Prioritize a fresh factorial test of L11H12 and L11H14 with L9H10 present and absent.** Track the effect separately on the correct logit and the log partition function, then locate the first nonlinear change in the residual stream. Keep punctuation-sensitive SAE detection as a second experiment. Treat feature-to-head mediation as unresolved. [NOTEBOOK_PLAN.md](NOTEBOOK_PLAN.md) specifies how the result could change either conclusion.
