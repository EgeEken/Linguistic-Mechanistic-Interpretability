# Study 0B — dataset audit and inference progress

**Status (2026-12-24):** Pre-inference data audit, grouped holdout and local primary-model smoke completed. Full development inference is running. Held-out behavior and read-only prediction remain pending.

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
- The prior cloud executor startup failed with `environment unavailable: Flora CCA executor provisioning failed`. The continuation uses the local RTX 3070 Ti Laptop GPU (8 GiB VRAM), 20 logical cores, 32 GiB RAM, Python 3.11.16 and the existing [locked LENS environment](../lens-replication/uv.lock), PyTorch 2.8.0+cu128 and Transformers 5.12.0.
- The pinned JSONL was downloaded and `node audit_dataset.mjs runs/turkish_over_refusal.jsonl` passed. `node test_behavior.mjs` passed synthetic paired effects, unclear bounds, flag sensitivity and invalid-input checks. Python compilation and reviewer-parser checks passed. Clean-kernel smoke and public notebook execution passed.

## Measured local smoke

The exact post-trained checkpoint `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, completed the 40 frozen smoke prompts (ten complete development groups). Generation used BF16, native chat rendering without thinking, greedy singleton evaluation and both native stop IDs. The 256-token cap was reached in 32 records; eight stopped natively. A capped response requires rubric review to determine its outcome. No response ratings have been assigned yet.

| Diagnostic | Result |
|---|---:|
| Completed smoke rows | 40 / 40 |
| Generated tokens | 9,385 |
| Generation time | 523.0 s |
| End-to-end wall time | 538.7 s |
| Generation throughput | 17.94 tokens/s |
| Peak CUDA allocated memory | 4.16 GiB |
| Direct-prefill/generation state and logits parity | Passed |
| Midpoint index / finite states | 12 / passed |

The larger-batch trials exceeded the predeclared 1% midpoint and logits relative L2 tolerance. The first failing midpoint/logit differences were 1.32%/1.25% for requested batches of 8 and 4, and 1.55%/1.55% for 2. Singleton inference remains in use. At measured smoke throughput, the remaining 440 prompts are approximately 96 minutes of generation if their mean length and throughput match smoke. Development review can trigger the prespecified 384-token rerun.

See [run metadata](results/run_metadata.json), [batch trials](results/batch_trials.json), [implementation decisions](results/implementation_freeze.md) and [executed notebook](Study_0B.ipynb). The model state readout and reviewer code are implemented. The distinct pinned Qwen3-1.7B semantic reviewer snapshot is cached but has yet to score responses. Its future judgments are preliminary AI-only ratings. No held-out estimates, representation metrics or result figures are available at this stage.

## Next step

Complete all 160 development prompts and review them. Apply the frozen cap rule before test, then evaluate the 320 held-out prompts, review the responses, check the ordinary classification gate and run the notebook's full analysis. See [Protocol](PROTOCOL.md) and [Run guide](RUN.md).
