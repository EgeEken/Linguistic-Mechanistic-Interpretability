# Turkish competence before circuit interpretation

**25 December 2026 · Gaperon-1125-1B and Qwen3-1.7B-Base**

[Rate the samples blind](README.md) · [Turkish](TR.md) · [English](EN.md) · [French](FR.md) · [Executed notebook](../Competence.ipynb)

**Gaperon shows some sensitivity to local Turkish cues. The evidence does not justify treating it as a reliable model of Turkish comprehension.** When two contexts called for opposite answers, it selected both correct verb forms or endings on four of 30 grammar pairs. It followed the change correctly on one of 30 contextual pairs. Its generated Turkish frequently degenerated into repetition. Native ratings are still pending.

The [previous study](../REPORT.md) measured how removing heads changed the probability of supplied reference tokens. Here we separately test whether the unmodified model can sustain a passage and whether it favors the right ending over another Turkish ending. We made no circuit interventions.

## Unedited generation

Both base models completed the same 36 original Turkish passages spanning everyday life, news, explanations, procedures, dialogue and narrative. We wrote English and French counterparts for the first two of each genre. The 60 prompts per model include both complete sentences and unfinished clauses. Every continuation appears in the review, including the empty strings. Generation was greedy for up to 48 new tokens with no repetition penalty. The same token limit can cover different amounts of text.

| Model | Language | Prompts | Repeated four-word sequence | EOS | Median generated characters |
|---|---|---:|---:|---:|---:|
| Gaperon | TR all | 36 | 28 | 3 | 132.0 |
| Gaperon | TR matched | 12 | 10 | 1 | 119.5 |
| Gaperon | EN matched | 12 | 10 | 0 | 191.0 |
| Gaperon | FR matched | 12 | 5 | 2 | 156.5 |
| Qwen | TR all | 36 | 16 | 0 | 132.0 |
| Qwen | TR matched | 12 | 5 | 0 | 132.5 |
| Qwen | EN matched | 12 | 4 | 0 | 192.0 |
| Qwen | FR matched | 12 | 2 | 0 | 157.0 |

“Matched” uses the same 12 scenarios in all three languages. The four-word flag looks for any repeated sequence within the continuation, ignoring punctuation and case. EOS indicates an explicit end token. All other generations reached the limit. [Full diagnostics](generation_summary.csv)

### Reading the outputs

These are observations from inspection, separate from the pending native ratings. Prompt IDs point to the blind review pages. Consult the key only after rating.

- **Grammar and meaning.** On Turkish 01 Gaperon repeats “bu kapıyı kapanıyordu”, pairing accusative marking with an intransitive verb. On 21 it completes “Bir hata fark ederseniz” with “, bir hata bulabilirsiniz.” The continuation resembles grammatical Turkish yet adds almost no information.
- **Progression.** On 19 the English recipe continues with cooking steps. The Turkish one loops on “bir çiçekle” after the lentils and olive oil. On 12 it lists successive winning scores for a single match.
- **Measurement failures.** The Turkish output on 25 repeats “um” within a single word, which the word-level flag misses. On 28 Gaperon shifts to English. On 08 it immediately ends both the Turkish and French completions. English also has many repeated sequences, including legitimate recipe instructions. A repeat count cannot identify which passages make sense.
- **Qwen comparison.** On 10 Qwen supplies a natural end to the opening sentence about guests attending a ceremony. On 25 the generated suffix turns “telefonum” into “telefonumun şarjı bitti”, which answers the question. On 19 the Turkish lentil recipe veers into fruit juice and sugar. On 32 it repeats “Balıkçı, sesin kaynakını buldu.” The expected form is “kaynağını”. Better choice scores leave room for substantial generation failures.

## Can the model choose appropriate Turkish?

Each of [60 Turkish items](pairs.tsv) contains two contexts and two endings. Both endings are Turkish. If we change the subject from “ben” to “sen”, the verb must change too. If a notebook moves from a table into a drawer, its location changes. Reversing the move reverses the intended answer. We ask the model to score each ending in each context, without multiple-choice labels or instructions.

A constant preference for one ending earns 1/2 per item. Getting **both** right requires changing the choice in the correct direction. Each domain has 30 independent scoring units in the analysis and 60 choices. Recurring constructions limit how much independent linguistic coverage that represents.

| Task | Gaperon correct | Qwen correct | Gaperon both right | Qwen both right |
|---|---:|---:|---:|---:|
| Subject agreement | 10/20 | 14/20 | 0/10 | 4/10 |
| Possessive agreement | 10/20 | 15/20 | 0/10 | 5/10 |
| Case government | 14/20 | 20/20 | 4/10 | 10/10 |
| **Grammar** | **34/60** | **49/60** | **4/30** | **19/30** |
| State changes | 7/20 | 13/20 | 0/10 | 4/10 |
| Who did what | 8/20 | 11/20 | 1/10 | 3/10 |
| Event consequences | 10/20 | 12/20 | 0/10 | 2/10 |
| **Context** | **25/60** | **36/60** | **1/30** | **9/30** |

![Choice accuracy and percentage of reversal pairs solved in both directions](choices.png)

### Some case sensitivity, little evidence of productive agreement

Gaperon's grammar accuracy was 56.7% [51.7%, 61.7%]. This passes the [frozen bootstrap rule](PROTOCOL.md). The evidence is fragile. On 26 of the 30 pairs it preferred the same ending twice. All four correct reversals involved case. There were no reversed errors, so the bootstrap cannot sample one. A post hoc exact two-sided sign test on those four changed preferences gives p = .125. This is too little evidence for a general grammar claim.

For example, Gaperon correctly favors “katıldık” after “Biz o gün toplantıya” and “ayrıldık” after “Biz o gün toplantıdan” (item 24). These are familiar local combinations. In item 01, it prefers “döndün” even with “Ben dün akşam eve geç”. The result is consistent with sensitivity to nearby case and verb combinations. Subject agreement often requires carrying a cue over several words. The subtypes also differ in candidate length, predictability and lexical overlap.

### Weak evidence for tracking facts in context

Gaperon scored 41.7% [33.3%, 50.0%]. It kept the same answer on 23 pairs, changed correctly on one and changed in the wrong direction on six. The result fails the primary criterion. It does not establish systematic below-chance performance.

On item 31, a notebook moves from the table to the drawer. Gaperon favors “masada.” by 1.46 nats. Reverse the move and it favors “çekmecede.” by 3.94 nats. Both are the old location. Qwen chooses the new location twice. This example illustrates the distinction between recognizing plausible words and using the stated update.

### How large is the comparison with Qwen?

Qwen3-1.7B-Base scored 81.7% [75.0%, 88.3%] on grammar and 60.0% [50.0%, 70.0%] on context. The paired advantage over Gaperon was **25.0 percentage points** [16.7, 33.3] for grammar and **18.3 points** [6.7, 30.0] for context. Qwen is a useful positive comparison for grammar. Its own context accuracy leaves substantial uncertainty.

The primary score sums log probabilities over each complete ending including the final period. Both models can prefer shorter token sequences. Dividing by ending length instead gave grammar scores of 56.7% and 73.3%, and context scores of 48.3% and 56.7% for Gaperon and Qwen respectively. The context gap then fell to 8.3 points [−1.7, 18.3]. This comparison depends on the scoring rule.

The [notebook](../Competence.ipynb) also measures how strongly each cue shifts the odds even when it fails to change the preferred answer. In Gaperon, 19/30 grammar cues and 14/30 context cues shifted odds toward the intended answer. The mean shifts were +0.60 and −0.52 nats respectively. A positive shift can be too small to overcome a strong preference for one ending.

## Does Gaperon struggle with the same task in English and French?

After inspecting the Turkish results we wrote [English and French versions](comparison.tsv) of **all 30 context items**. This supplementary comparison used Gaperon only, with the same scoring rule. We did not translate the agreement and case tests, whose grammatical contrasts differ by language.

| Gaperon context task | Correct choices | Both directions correct | Paired advantage over Turkish in percentage points [95% interval] |
|---|---:|---:|---:|
| Turkish | 25/60 | 1/30 | — |
| English | 41/60 | 13/30 | +26.7 [16.7, 36.7] |
| French | 36/60 | 9/30 | +18.3 [5.0, 33.3] |

Gaperon has difficulty with these scenarios even in English and French. The scores are appreciably worse in Turkish. The comparison helps rule out the idea that the setup makes appropriate responses equally unlikely in every language. Translation choices, segmentation, cue distance and prior exposure remain possible explanations. The design cannot tell us whether other models generally treat Turkish differently.

## How to interpret this audit

- The [protocol](PROTOCOL.md) and [stimuli](prompts.tsv) were [frozen before generation](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/commit/f63d200c594389a7d33136ecbedd2791b1166c6d). [Turkish pairs](pairs.tsv) were [frozen before scoring](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/commit/0d20f5988f9c8ab87fe64c671a4264bd2fde5e0b). [Translations](comparison.tsv) and the sign test were added after seeing Gaperon's Turkish results. They are exploratory.
- We used 10,000 bootstrap resamples of whole reversal pairs, keeping ten items per subtype and the models together. The two Gaperon choice intervals use 97.5% coverage each. Others use 95%. These intervals describe variation among these items. They omit uncertainty from shared templates, generation settings and label judgments. Degenerate intervals in small groups do not imply certainty.
- The examples are original, purposively varied and separate from the prior FLORES evaluation. They are not a population sample or a validated Turkish benchmark. Labels are inspectable and pending native review. Some event consequences are defaults, not entailments. Contexts such as the phone call in item 43 assume an ordinary outcome. Case selection can also interact with omitted arguments and verb sense. No cases were dropped.
- Greedy decoding can exaggerate repetition. Changes to sampling, longer prompts, more domains or another checkpoint might change the picture. The two base models differ in tokenizer, size and training. No causal claim about pretraining follows.

## Decision for the mechanistic study

Keep the previous Turkish effect as a measurement of **loss on observed Turkish tokens under teacher forcing**. The model was handed the correct history at each step. A large ablation cost on those tokens can coexist with poor agreement, weak state tracking and severe free-generation loops. It does not establish a circuit for understanding Turkish. The language-sensitive period feature cannot settle the issue either.

Pause the broad circuit claim. First review the blinded samples and audit the pair labels. A larger independent Turkish case-government and agreement benchmark, with held-out verbs, balanced cue distance and a model that passes the task, is a more defensible starting point. Gaperon can remain a weak-baseline comparison. Qwen deserves follow-up for agreement and case, with a separate gate for contextual reasoning.

[All estimates](estimates.csv) · [Per-item margins](item_results.csv) · [Language comparison](comparison_results.csv) · [Run instructions](../RUN.md)
