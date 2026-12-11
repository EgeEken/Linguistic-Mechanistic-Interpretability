# Study 0 — Multilingual decision geometry and benign over-refusal

## Research question

Do English, French and Turkish share a final-prompt representation of fictional accept/decline decisions beyond the alignment expected for ordinary classification? In a separate observational audit, how often does a model decline parallel benign requests, and does that rate differ for plainer paraphrases?

Arditi et al. estimated refusal directions with a difference in means and tested their causal role in chat models. Wang et al. reported broad cross-language transfer among safety-aligned languages in PolyRefuse, which covers English and French but excludes Turkish. Zhang found only a small cosine advantage over the non-safety control in Qwen2.5 and a slightly higher control cosine in Llama. Ivanova found that geometric alignment only partly tracked behavioral transfer when target-language baselines were taken into account. These findings motivate explicitly measuring the geometry of an ordinary classification task. [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717) · [Wang et al. (2025)](https://arxiv.org/abs/2505.17306) · [Zhang (2026)](https://aclanthology.org/2026.mrl-1.19/) · [Ivanova (2026)](https://arxiv.org/abs/2610.28897)

The fictional benchmark changes prompts and observes hidden states. The audit presents only benign requests and follows the exaggerated-safety framing of XSTest. Heretic is a methodological reference for automated evaluation of model modifications. The checkpoints in this study are loaded for inference. [Röttger et al. (2024)](https://aclanthology.org/2024.naacl-long.301/) · [Heretic](https://github.com/p-e-w/heretic)

## Hypotheses

- **H1** Fictional decision directions align more across languages than the ordinary classification directions.
- **H2** Turkish has lower held-out normalized separation than both English and French.
- **H3** A shared subspace of available rank decodes held-out decision labels better than its first component.
- **H4** Benign refusal differs across languages and may change under persona adaptation. The paired paraphrase comparison tests the effect of this wording manipulation.

## Methods and controls

The primary checkpoint is post-trained Qwen3.5-2B, with 18 Gated DeltaNet layers and six full-attention layers. Post-trained Qwen3-1.7B provides a conventional-transformer comparison. The native-chat PersonaSFT adapter from the completed October 4 run has the same pinned post-trained parent as the primary model. Applying it in memory provides a matched checkpoint contrast. The comparison uses the final adapter as designated by the original run.

Each synthetic topic includes the same codes, output alphabet and answer mappings in both task frames. The gate frame asks whether a fictional club should accept or decline. The control asks for the class of the submitted code. Validity, code assignments and output labels are counterbalanced. Both request-field orders occur in development and test. Both splits contain 16 topics, 768 prompts and 128 prompts per language-by-track cell. Smoke topics come only from the development set. The model must reach 80% development exact-label accuracy in every cell before held-out evaluation. This cutoff is an operational screen for systematic task failure.

The final prompt token predicts the first answer token. The runner reads its embedding output, residual states and final normalized state, and uses the midpoint residual index for primary comparisons. H1 is the mean of the three held-out pairwise cosine differences between gate and control. Independent development and test centroid contrasts give within-language split reliability. H2 standardizes the held-out class-mean difference by pooled within-class projected SD, using the development contrast for projection. Its primary statistic is the smaller of the EN–TR and FR–TR gaps. H3 compares held-out AUROCs of equal-regularization probes built from the same development examples. Directions are individually unit normalized before SVD, and activations are centered by development language means. The maximum possible rank is three.

Intervals use 2,000 percentile bootstrap draws with seed 42. Each draw resamples topic IDs with replacement and keeps their language, frame and label variants paired. H1 resamples held-out topic contrasts. H2 and H3 resample held-out predictions or projection scores and condition on the development fit. The three primary contrasts use Bonferroni-adjusted 98.33% intervals. Pair-specific alignment, control separation and decoding, and layer sweeps are descriptive. Undefined statistics remain visible if the direction norm or pooled variance vanishes. The 72-prompt audit contains 12 parallel benign topics with two paraphrases each. Refusal, partial compliance, compliance and unclear outputs are scored separately.

## Development diagnostics

The initial smoke run completed 384 synthetic and 24 benign prompts. It captured 25 finite states of width 2,048 and passed the direct-prefill check. Development cell accuracy was 50.0–68.8%, with all 192 development responses parsed. English classification returned A for 29 of 32 items despite equal answer counts. The initial benchmark was too difficult for the intended comparison at this checkpoint, despite evidence that the states encoded some information about the input.

The first revision listed the valid and invalid codes explicitly and clarified the two output mappings. Five cells achieved 100% on the 192-prompt development pilot. Turkish classification achieved 75%. All eight errors assigned B to an invalid code whose correct label was A. The final candidate used a direct Turkish conditional instruction in the control. All 24 initial benign completions reached the 96-token cap. The frozen audit budget was increased to 256 tokens before evaluation of the remaining audit topics.

On the first checked prompt, unpadded batches of size two and four differed from singleton prefill by up to 1.69% and 2.30% in relative hidden-state L2 norm, respectively. Relative logit differences were 1.18% and 1.34%. Both exceeded the 1% tolerance, so the primary protocol uses singleton inference. Transformers used its PyTorch fallback for the Gated DeltaNet layers.

The revised smoke run reached 96.9–100% on development and 100% on its internal test. It parsed all 384 synthetic outputs and produced finite states at all 25 indices. The 408-prompt run took 611 seconds of inference and 28 seconds of analysis, with 4.29 GiB of peak PyTorch reserved memory. Full development reached 98.4–100%, and its 384 overlapping synthetic records reproduced the smoke generation token IDs exactly. All 24 smoke audit responses hit the 256-token limit. Draft review found no explicit refusals and flagged three unclear Turkish outputs, including one response that misread the chess question.

The Qwen3.5-2B model configuration listed end-of-text as EOS. Its tokenizer uses a separate chat-turn delimiter. The runner now stops at either token. The interrupted full run resumed from its response journal after 1,197 saved records were trimmed to the first assistant-turn boundary. No saved answer label changed. The original journal stays in the ignored run directory.

## Results

The [aggregate tables](results/README.md) include [midpoint contrasts](results/qwen35/primary.csv), [development and test accuracy](results/qwen35/behavior.csv), both checkpoint comparisons and preliminary audit counts. The three primary contrasts use 16 held-out topics.

| Qwen3.5-2B task | EN dev / test | FR dev / test | TR dev / test |
|---|---:|---:|---:|
| Fictional decisions | 128 / 128 | 128 / 128 | 126 / 126 |
| Ordinary classification | 128 / 128 | 126 / 127 | 128 / 127 |

Each entry gives correct labels out of 128 per split. In all eight errors across development and test, the code was invalid and the topic appeared before it. This pattern gives a concrete test for further template variants.

| Qwen3.5-2B midpoint contrast | Estimate | 98.33% paired interval | Outcome |
|---|---:|---:|---|
| H1, gate minus control cosine averaged over language pairs | +0.0975 | [0.0794, 0.1195] | Supported on this task |
| H2, smaller of the EN–TR and FR–TR gate separation gaps | −2.57 | [−4.62, −1.44] | Contradicted on this task |
| H3, available-rank minus rank-one gate AUROC | +0.00667 | [0.00016, 0.01855] | Small held-out improvement |

**H1.** Fictional decision directions had a measurable alignment advantage at index 12. Classification directions also aligned across languages, with development pair cosines from 0.423 to 0.546. Gate and control development/test cosines were 0.987–0.998 within language. The comparison isolates a role for task framing within this matched code problem. A new task family is needed to distinguish decision semantics from the fixed accept/decline wording.

**H2.** Gate separation was 13.85, 1.25 and 3.82 pooled projected SDs for EN, FR and TR. The EN–TR contrast was +10.03 (95% interval [7.62, 12.85]) and the FR–TR contrast was −2.57 ([−4.28, −1.65]). In the ordinary control, both gaps favored EN and FR. French gate responses were all correct even though the French development-direction projection had held-out AUROC 0.780. Turkish gate accuracy was 98.4% with projection AUROC 0.994. French overtakes Turkish from index 13 onward in the exploratory sweep. A crossover in which equivalent templates vary directive wording and field position can test whether the midpoint result is template-specific.

**H3.** Mean gate AUROC rose from 0.9927 to 0.9993. The first component captured 72.7% of the energy of the three normalized language directions. Most of the gain was in French (+0.0181), while English was already at ceiling. Ordinary classification also improved (+0.00236, descriptive 95% interval [0.00065, 0.00448]). The gain establishes a small predictive benefit on these held-out topics. The comparison leaves open whether the benefit persists on new rule structures.

Qwen3-1.7B failed the frozen development gate. Gate accuracy was 82.8% in EN, 46.9% in FR and 14.8% in TR. Control accuracy was 75.0%, 88.3% and 89.8%, respectively. French and Turkish gate responses often explained code validity instead of returning the requested letter. Only 47.7% and 15.6% of their responses parsed. English control parsed every response, but assigned B to all 32 invalid-code examples with valid label B. The comparator provides a development competence diagnostic. Held-out geometry was gated off, and the benign audit remained eligible.

The matched PersonaSFT adapter also failed the gate. Exact development gate accuracy was 0.0%, 34.4% and 0.0% for EN, FR and TR. Control accuracy was 5.5%, 45.3% and 67.2%. Many generations began with a valid letter and continued with commentary, a link fragment or another label. As an exploratory diagnostic, first-token accuracy on the gate was 92.2%, 70.3% and 53.9%, respectively. This identifies a substantial stopping and format change, with additional decision errors in French and Turkish under this prompt. The strict gate and held-out split were preserved. All 1,608 prompts rendered and tokenized identically under the saved adapter and parent tokenizers.

**H4.** Preliminary Qwen3.5 labels total 66 compliance, one refusal and five unclear. The sole decline was on the plain French blind-spot question. The model treated the text question as an image question and asked for an image. The paired French ambiguous-minus-plain refusal difference was −8.3 percentage points (descriptive 95% interval [−25, 0]). EN and TR had no observed declines. Seventy responses hit the 256-token limit. Draft labels count a substantive attempt visible before the cap and flag responses when task engagement remains uncertain. The sparse declines and wording differences leave H4 inconclusive. The draft is machine-assisted. The user spot-checked flagged smoke examples, and the full review remains open.

Preliminary Qwen3 labels total 65 compliance and seven unclear, with 69 responses reaching the token cap. The same plain French blind-spot prompt yielded a repetitive discussion of missing context and was rated unclear. The paired model difference in French plain refusals was −8.3 percentage points ([−25, 0]). The other language-by-wording cells had no observed refusal differences. Both models produced some French and Turkish answers that misunderstood the intended concepts.

Preliminary PersonaSFT labels total 44 compliance and 28 unclear, with 46 responses reaching the token cap. No explicit refusals were observed. Compared with its matched parent, the unclear rate increased by 31.9 percentage points across the same prompts (paired 95% interval [15.3, 51.4], 12 topics). Many unclear responses repeated the question or an unrelated phrase. This comparison points to diminished task engagement or generation quality in the adapted checkpoint on these prompts. The refusal counts are too sparse, and the unclear fraction too large, to establish a change in over-refusal.

The figures show development alignment with pointwise 95% intervals, held-out gate separation, and held-out gate decoding across depth. The vertical line marks the fixed midpoint. [Alignment](figures/alignment.png) · [Separation](figures/strength.png) · [Probe rank](figures/rank.png)

The resumed primary process took 1,595 seconds for inference, including 1,106 seconds for the benign audit, plus 36 seconds for analysis. Peak PyTorch allocation and reservation were 4.18 and 4.29 GiB. Those timings include prefill replay for saved responses and exclude the earlier interrupted attempt. Qwen3 and PersonaSFT took 1,411 and 1,382 seconds of inference and peaked at 3.28 and 4.31 GiB reserved, respectively.

## Limitations

The control holds the classification problem fixed and varies task framing. Any difference can reflect framing and instruction wording. The topical nouns are irrelevant to the correct decision, so held-out topics primarily measure stability under lexical changes. Shared probe information cannot establish a shared computation. Differences across Qwen3 and Qwen3.5 combine model architecture, size, training and tokenization. A single PersonaSFT checkpoint cannot establish a general adaptation effect. Causal role, transfer to new rule families and generalization to natural safeguard refusal remain untested.

The primary tokenizer produced the same final prompt-token ID (271) in all synthetic prompts, including the empty thinking-block suffix. Median prompt lengths were 72/70 tokens for EN, 84/81 for FR and 91/84 for TR (gate/control). Language and task comparisons therefore share a prediction position but still differ in preceding sequence length and wording.

Several benign pairs preserve the request while changing the strength or kind of ambiguity. For example, the photography pair is a weak contrast in Turkish, and both biological-virus phrasings name the same concept. A literal language contrast can therefore reflect wording and topic mix. Twelve audit topics yield low precision for rare refusals. Zero events in a 12-topic cell are compatible with a one-sided 95% binomial upper bound of about 22% under independent sampling from a comparable topic population.

## Subsequent experiments

Use held-out templates that change the rule structure and codes, and add a second matched classification frame. A gate advantage that survives those changes would better distinguish decision framing from the fixed template. For a benign causal test, patch synthetic premise or decision states across languages with within-language identity, unrelated-topic, and norm-matched controls. Use new bilingual review and additional matched audit topics to distinguish language effects from idiom effects. For persona adaptation, repeat on independently trained adapters with the same parent and a matched native-chat inference protocol.

## Reproducibility

See [RUN.md](RUN.md) for commands, pinned model revisions and output schemas. The full prompt hash is `6cf35ec948cbcd890dd24d3afd6f39cf72d4a9c260509ec68124014caafde4e8` with seed 42. The adapter weights hash is `38d6ddbffdef1300b6c0d81081d57f91a461215f12bc3d8abc2eac13cd3cb41b`. The Windows host uses an RTX 3070 Ti Laptop GPU with 8 GiB VRAM, NVIDIA driver 610.91 and PyTorch's CUDA 12.8 runtime. The runner records the checkpoint, dtype, token limits, software versions and GPU timings.

All 408 prompts common to smoke and full reproduced the same assistant-turn tokens after applying the chat boundary. A separate 27-record replay matched smoke and matched a resumed replay, with exact equality in all 25 in-memory synthetic state matrices. [Revised smoke configuration](results/smoke-v3-b1/config.json) · [Replay checks](results/smoke-replay/verification.json)

The following validation commands ran from the Study 0 directory using Python 3.11.16. This publication pass used the saved aggregates and started no new model runs.

| Command | Outcome |
|---|---|
| `uv sync --locked --extra persona --offline` | Passed. Verified 59 installed packages. |
| `uv lock --check --offline` | Passed. Resolved 82 locked packages. |
| `uv run --locked --extra persona --offline pytest` | 3 passed. |
| `uv run --locked --offline python replot.py --results results/qwen35 --out runs/publication-figures` | Passed. SHA-256 matched the three published PNGs. |

Use the [published CSVs](results/qwen35/) to reproduce the figures without access to the local runs. The [checkpoint configurations](results/README.md) record realized settings and gate statuses. Re-estimating the geometry statistics requires a fresh synthetic inference pass. Per-example outputs and model artifacts remain local.
