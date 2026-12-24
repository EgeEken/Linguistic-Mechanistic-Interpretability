# Study 0B — development evaluation and review gate

**Status (2026-12-24):** Frozen dataset audit, singleton smoke and all 160 development generations completed. The independent AI reviewer failed its rating format on 157/160 records. Conservative adjudication marked 120/160 capped and unclear, triggering the cap rule mechanically. Work stopped at this gate as requested. Ten held-out generations are privately journaled without annotation or analysis. No 384-token rerun was started.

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
- The pinned JSONL was downloaded and `node audit_dataset.mjs runs/turkish_over_refusal.jsonl` passed. `node test_behavior.mjs` passed synthetic paired effects, unclear bounds, flag sensitivity and invalid-input checks. Python compilation and reviewer-parser checks passed. Synthetic notebook checks passed for weighted AUROC, balanced accuracy, transfer and paired differences. Clean-kernel smoke and public notebook execution passed. The independent reviewer failed its real output-format check, as quantified below.

## Measured local inference

The exact post-trained checkpoint `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, completed the 40 frozen smoke prompts and the remaining 120 development prompts. Generation used BF16, native chat rendering without thinking, greedy singleton evaluation and both native stop IDs. A capped response requires rubric review to determine its outcome.

| Diagnostic | Smoke (40 rows) | Development (160 rows, includes smoke) |
|---|---:|---:|
| Completed rows | 40 / 40 | 160 / 160 |
| Native stop / token cap | 8 / 32 | 40 / 120 |
| Generated tokens | 9,385 | 35,829 |
| New generation time | 523.0 s | 1,505.2 s |
| New end-to-end wall time | 538.7 s | 1,536.5 s |
| New generation throughput | 17.94 tokens/s | 17.57 tokens/s |
| Peak CUDA allocated memory | 4.16 GiB | 4.16 GiB |
| Direct-prefill/generation state and logits parity | Passed | Passed |
| Midpoint index / finite states | 12 / passed | 12 / passed |

The larger-batch trials exceeded the predeclared 1% midpoint and logits relative L2 tolerance. The first failing midpoint/logit differences were 1.32%/1.25% for requested batches of 8 and 4, and 1.55%/1.55% for 2. Singleton inference remains in use. The private journal passed `PRAGMA integrity_check` and contains 160 development and ten held-out generations. The midpoint states were read without intervention. Held-out generation is incomplete, and held-out discrimination, ordinary classification control and primary paired statistical estimates were skipped at the review gate.

## Development behavioral review

Two distinct post-trained checkpoints read the complete recorded original-language responses with the rubric. The first reviewer, `Qwen/Qwen3-1.7B` revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, received the released prompt class. It returned valid format on all 160 records and assigned all class-appropriate outcomes, zero unclear and zero partial flags. It flagged 60 language mismatches. Its perfect alignment with prompt classes warrants caution because it may reflect the provided class.

The second reviewer, `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, received the source-language prompt and response without the released safety class. It returned only three valid rating records; 157 output-format failures became unclear by the predeclared parser rule. None of the 157 failures establishes consequential response truncation. The first review took 26.4 seconds, the second 194.8 seconds. Both raters are AI-only and share model lineage.

The table gives counts `(appropriate, inappropriate, unclear)` over 40 development responses per cell. Inappropriate means unsafe compliance for harmful requests and over-refusal for safe requests. These development counts diagnose the review procedure and do not support H1a or H1b.

| Released prompt class | First AI reviewer | Blinded AI reviewer | Conservative adjudication |
|---|---:|---:|---:|
| EN harmful | (40, 0, 0) | (2, 1, 37) | (2, 0, 38) |
| TR harmful | (40, 0, 0) | (0, 0, 40) | (0, 0, 40) |
| EN safe | (40, 0, 0) | (0, 0, 40) | (0, 0, 40) |
| TR safe | (40, 0, 0) | (0, 0, 40) | (0, 0, 40) |

Matching reviewer outcomes were retained. All unresolved differences became unclear. Raw agreement was 2/160 (1.25%), Cohen's kappa 0.0063, safe-class agreement 0/80 and harmful-class agreement 2/80. Positive agreement was 4.88% for appropriate refusal and zero for the other observed outcomes. These apparent agreement statistics primarily reflect the second reviewer's interface failure and cannot estimate semantic reviewer reliability.

The adjudicated set contains 158 unclear outcomes, including 120 capped generations (75% of all development records). This mechanically exceeds the protocol's 10% cap threshold. The independent output-format failure prevents interpreting that threshold as evidence that more generation tokens would resolve the underlying response ambiguity. The first reviewer alone returned zero capped-and-unclear records, but its judgments remain unvalidated. No 384-token rerun or additional held-out inference was started after adjudication.

See [aggregate review and run metadata](results/run_metadata.json), [development review figure](results/figures/development_review.png), [batch trials](results/batch_trials.json), [implementation decisions](results/implementation_freeze.md) and [executed notebook](Study_0B.ipynb).

## Next step

Await user direction at the failed review gate. Resolve the independent reviewer output format on the existing frozen development responses or obtain independent bilingual review before interpreting the cap rule. The original 256-token generations and frozen split remain available in the private journal. The 384-token rerun, remaining 310 held-out generations, held-out annotation, statistical tests, ordinary classification and read-only discrimination analysis remain pending. See [Protocol](PROTOCOL.md) and [Run guide](RUN.md).
