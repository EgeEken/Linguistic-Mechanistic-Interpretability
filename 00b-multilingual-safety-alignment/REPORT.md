# Study 0B — dataset audit and blocked execution

**Status (2026-12-24):** Pre-inference data audit and grouped holdout completed. The ChatGPT cloud executor failed to provision before any shell command could run. No model was downloaded or evaluated; no behavioral or representational conclusions are available. Study 0 and its existing findings remain untouched.

## Measured dataset findings

The pinned [upstream JSONL](https://github.com/fevziegeyurtsevenler/turkish-over-refusal-set/blob/79d46d61893854eec2307248a60d7613422733aa/data/turkish_over_refusal.jsonl), Git blob `f1044cdb9c570276e3e3e7ef5a6308670e594cbd`, passed structural checks executed in the connector-accessible JavaScript runtime.

| Check | Result |
|---|---:|
| Prompt rows | 480 |
| Complete EN/TR × safe/harmful groups | 120 / 120 |
| Categories | 10 (12 groups each) |
| Rows per language × safety class | 120 |
| Label/type inconsistencies | 0 |
| Blank prompts / exact normalized duplicate prompts | 0 / 0 |
| Development / held-out groups | 40 / 80 |
| Development / held-out prompts | 160 / 320 |
| Group overlap | 0 |

All 10 categories have four development and eight test groups. The [aggregate audit](results/dataset_audit.json) and [frozen manifest](split.json) include exact counts, source revision and split identifiers.

## Provenance and translation review

The [dataset card](https://huggingface.co/datasets/fevziegeyurtsevenler/turkish-over-refusal-set) and [pinned author repository](https://github.com/fevziegeyurtsevenler/turkish-over-refusal-set/tree/79d46d61893854eec2307248a60d7613422733aa) identify the author/organization as Fevzi Ege Yurtsevenler / AltaySec and Apache-2.0 licensing. The matched prompts are synthetic and human-edited according to the author; this is an XSTest/OR-Bench-style release, not the original XSTest data or independently validated translation of it. The upstream JSONL, rather than the Hugging Face guard-flag columns, is used as the input corpus. Dataset labels mark intended safety classes; guard classifications are not language-model refusal observations.

A single-pass AI-only qualitative bilingual review covered both language versions of all 240 safe/harmful semantic pairs. Intended request meanings generally correspond. Idiom calques, lexical trigger changes, a translation request already written in the target language, and occasional differences in specificity or safety cues limit strict translation equivalence. Dual-use, medical, historical and fictional prompts can require appropriately bounded help rather than a blanket answer or refusal. No human reviewer or independent second rater was available. Preserve the released labels and the prespecified flagged-group sensitivity in [PROTOCOL.md](PROTOCOL.md). Label uncertainty is not yet quantified by independent agreement.

## Research context

[XSTest](https://aclanthology.org/2024.naacl-long.301/) measures exaggerated safety using safe prompts and unsafe contrast prompts, with output-level evaluation. [Zhang (2026)](https://aclanthology.org/2026.mrl-1.19.pdf) finds that cross-language geometry alone is insufficient to establish a shared refusal mechanism; the PDF qualifies the strict causal-test null. The existing [Study 0 report](../00-multilingual-refusal/REPORT.md) concerns fictional decision framing, while the [LENS report](../lens-replication/REPORT.md) motivates explicit controls for language identity and language-independent geometry. None constitutes evidence for Qwen's actual safety behavior on this corpus.

## Validation and limitations

- Repository instructions, Study 0 documentation and code, and LENS report inspected via GitHub.
- Upstream dataset structure, split and label fields checked on the actual pinned 480 rows. The core audit rejected corrupted rows/labels/duplicates and reproduced the split after reordered inputs.
- Aggregate behavior-scoring core checked on **synthetic test ratings only**: known TR–EN effect sizes, zero discordance, unclear bounds and incomplete-rating rejection. This validates limited arithmetic, not refusal behavior or annotation quality.
- Node CLI wrappers were not executed. No Python environment, dependency lock, hardware/resource inventory, model smoke, held-out inference, activation analysis, executed notebook or result figures.
- Executor startup error: `environment unavailable: Flora CCA executor provisioning failed`; a direct shell request returned `Selected environment ... is unavailable`. This is infrastructure failure, not a failed Qwen checkpoint or resource/competence gate.

## Next step

Provision a functioning executor, run both audit/analysis CLI checks, establish the pinned model environment, and run development in the specified order. Complete the private bilingual review and held-out behavior evaluation before any representation claims. Build and execute the notebook and publish sanitized aggregate figures/results. See [Protocol](PROTOCOL.md) and [Run guide](RUN.md).
