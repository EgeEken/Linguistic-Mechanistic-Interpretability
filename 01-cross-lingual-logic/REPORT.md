# Study 1 — preliminary cloud feasibility results

**Status (2026-12-24):** real-model baseline complete for reduced CPU smoke and reduced primary pilot. The preset competence gate failed. No scientific activation-patching result is available. The complete reduced exploratory FP32 smoke replay passed; CPU BF16 smoke failed numerical validation. Full study pending.

## Findings

- **Primary checkpoint:** Qwen3-1.7B-Base fails the 60% development gate in every language; no held-out continuation meets the six-correct-prompt criterion (0/30). Qwen3-0.6B-Base also fails (0/20). This is evidence against the adequacy of the current task/checkpoint/prompt configuration, not against shared reasoning representations.
- The 1.7B held-out accuracy is close to uniform three-label chance. Unknown recall is 2/30 EN, 0/30 FR and 5/30 TR; entailment recall is 10/15, 7/15 and 9/15, and contradiction recall 10/15, 14/15 and 9/15. Clean accuracy (43.3%, 46.7%, 40.0%) exceeds corrupted accuracy (30.0%, 23.3%, 36.7%). The model appears substantially worse at distinguishing underdetermination from definite conclusions on these templates. Do not equate this with a general inability to reason.
- BF16 top-logit ties are frequent (16.7–30.0% of primary held-out prompts). Even an optimistic tie oracle on development yields only 37.5%, 32.5%, 37.5% EN/FR/TR, so deterministic tie-breaking alone cannot explain the gate failure. The majority semantic class (unknown) accounts for 50% of held-out prompts; uniform A/B/C chance is 33.3%.
- On the 0.6B real-model smoke, BF16 prefix-only/full-run comparison failed at layer 27. Identity, capture/no-hook and final-layer null were exactly equal in logits. A separate development-only FP32 validation of the real checkpoint passed all 15 checks; prefix/full relative L2 at layer 27 was 8.07e-7 versus 1.34e-2 in BF16. This supports a numerical-precision explanation, not a violation of causal masking. Retain the original tolerances; use FP32 on CPU for interventions unless a low-precision route passes validation.

## Baseline accuracy

Each underlying instance contributes four prompts per language (two continuations × two conditions). Values are accuracy and descriptive 95% percentile bootstrap intervals, resampling logical IDs (1,000 draws, seed 42). Degenerate intervals in the very small smoke dev split reflect identical per-ID outcomes, not population certainty. The models use different reduced ID sets; the rows do not constitute a paired checkpoint-size comparison.

| Checkpoint / split | IDs | Prompts / language | EN | FR | TR |
|---|---:|---:|---:|---:|---:|
| 0.6B dev | 5 | 20 | 25.0 [25.0, 25.0] | 40.0 [25.0, 60.0] | 25.0 [25.0, 25.0] |
| 0.6B held-out | 10 | 40 | 27.5 [20.0, 35.0] | 27.5 [25.0, 32.5] | 32.5 [25.0, 45.0] |
| 1.7B dev | 10 | 40 | 25.0 [15.0, 40.0] | 27.5 [17.5, 40.0] | 22.5 [15.0, 32.5] |
| 1.7B held-out | 15 | 60 | 36.7 [28.3, 43.3] | 35.0 [28.3, 41.7] | 38.3 [30.0, 46.7] |

All percentages above use the original BF16 three-token constrained classification, not free generation. See [baseline figure](results/cloud-2026-12-24/baseline-competence.pdf), [class recall figure](results/cloud-2026-12-24/class-recall.pdf), [0.6B summary](results/cloud-2026-12-24/Qwen3-0.6B-Base-baseline.csv) and [1.7B summary](results/cloud-2026-12-24/Qwen3-1.7B-Base-baseline.csv) for family, clean/corrupt, outcome, and token-length breakdowns. Compact per-prompt decision tables include correct-answer margin, top-tie flag and optimistic top-label membership, but not raw logit arrays or prompts.

## Exploratory FP32 smoke replay

Replayed the same 0.6B reduced smoke in FP32, retaining all original tolerances, fixed dataset and case selection, and all controls. The 180 baseline prompts still failed competence (dev 30.0%, 35.0%, 30.0%; held-out 27.5%, 30.0%, 22.5%; no ties and zero eligible continuations). The low-accuracy override was only to verify integration. All eight pipeline sanity checks passed. All 216 intervention rows completed: one ID, two continuations × nine pairs × four interventions × three layers; 5m35s total.

At layer 14, mean raw margin changes were +0.01000 cross-language and +0.01173 within-language for transfer, compared with +0.00870/+0.01018 unrelated, −0.00188/+0.000003 same-premise and −0.00274/−0.00327 random. At layer 27, all aggregate means were within 3.4e-6 of zero, consistent with the final-layer null. The mean clean-minus-corrupt denominator was **−0.00978**, so aggregate recovery is undefined. H1/H2 diagnostic ratios are missing; H3 minimum paired advantage is −0.000213, with both positive effects and both correct answers in 0% of cross-language pairs. One ID cannot supply inferential CIs; these values only describe the integration case and are not tests of the hypotheses.

[Raw control effects figure](results/cloud-2026-12-24/smoke-fp32/control-effects.pdf), [control aggregates](results/cloud-2026-12-24/smoke-fp32/control_aggregate.csv), [pair/family summary](results/cloud-2026-12-24/smoke-fp32/patch_summary.csv), [diagnostic contrasts](results/cloud-2026-12-24/smoke-fp32/hypotheses.json), [sanity checks](results/cloud-2026-12-24/smoke-fp32/sanity_checks.json).

## Hypotheses

| Hypothesis | Planned effect and comparison | Result |
|---|---|---|
| H1 | Mid-layer cross/within recovery ratio and CI; equivalence interval [0.8, 1.2] | Not tested: gate failed, 0 eligible continuations. |
| H2 | Early FR/EN minus TR/EN recovery, also 8-token length-matched subset | Not tested: gate failed. Baseline language differences cannot establish a representation difference. |
| H3 | At middle layer, minimum paired-continuation logit-margin advantage over same-answer unrelated donors; positive transfer on both variants | Not tested: 0 eligible paired IDs. |

No valid competence-gated intervention effect sizes or causal CIs can be estimated for H1–H3. This is a gate failure, not a measured zero or a null equivalence result. Do not interpret exploratory low-accuracy patches as evidence. Preserve within-language, same-premise, unrelated, norm-matched random, identity and final-layer null controls.

## Method and validation

- Prompt version 1, seed 42; independent truth-table entailment. All languages and both continuations remain grouped by canonical logical ID. Held-out templates and entities differ from development. Constrained labels are in-context single tokens [362, 425, 356]. Each model prepared every prompt successfully. Both are base checkpoints; no finetuning, chat template, or quantization.
- Checkpoints `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd` and `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. Dataset SHA-256 smoke `aa5d754cc51f3e906e3df9eb54f64fbb34655226b06550b60ae071b13c4cf677`, pilot `cceea0b89958b44006e28be134d02f103860335ec40b683fc1409475da8405ba`. See [frozen reduced protocol](results/cloud-2026-12-24/protocol.md) and model metadata files for counts and dependencies.
- Real BF16 pipeline smoke: 180 prompts; gate bypassed **only** for integration, 1 ID selected by fixed seed, 3 layers planned (0, 14, 27). No intervention CSVs produced because mandatory prefix check failed. [Actual smoke checks](results/cloud-2026-12-24/smoke-bf16-sanity.json) record the failures and exact identity/null checks. Development-only [precision diagnostics](results/cloud-2026-12-24/precision-checks.json) found BF16 direct-vs-runner logit max difference 0.125 versus FP32 5.72e-6; all FP32 checks passed, including continuation invariance and norm matching. Diagnostic mid-layer cross-language insertion changed a logit by 0.1003 in FP32; this is a single-case hook check, not an outcome-level effect or causal evidence.
- Code changes retain thresholds, record failed/passed real-model checks before stopping, validate baseline reuse settings, and add ID-bootstrap intervals and tie rates. Tests: `python -m pytest -q` from root (see RUN.md). All original 16 tests passed before edits; 17 passed after edits (one unrelated pytest-plugin deprecation warning). Dependency check and pinned CPU requirements dry-run resolution passed; root CUDA lock not validated on CPU. [CPU environment pins](requirements-cloud-cpu.txt) reflect the measured environment.
- Cloud: AMD EPYC 9V45, 9 logical CPUs available, 9.7 GiB RAM, 19 GiB initial free disk, no CUDA. Python 3.12.16, Torch 2.8.0+cpu, Transformers 4.57.6, NumPy 2.5.5. 9 Torch threads, batch 8, BF16 weights/inference, no shared demonstration KV cache. Exact checkpoint blobs were downloaded; 1.7B SHA-256 verified. Smoke BF16 run took 73 s including failed check; primary 300-prompt baseline and gate took 233 s (1.29 prompts/s). Full pilot baseline alone would take ~28 min at observed mixed-language throughput; intervention sweep requires substantially more time. The reduced pilot preserved all gates and planned controls instead of changing them after seeing outcomes.
- [Executed notebook](cloud-results.ipynb) recomputes baseline accuracy, clustered intervals, class recall, eligibility, precision diagnostics and publication figures from committed small artifacts. Cloud sandbox blocked both TCP and IPC Jupyter kernel sockets; executed each code cell sequentially in a fresh IPython process and captured outputs. Conventional clean-kernel Run All remains to be verified on a machine allowing kernel sockets.

## Next step

Inspect development-only errors in a new prompt version: include counterbalanced demonstrations for each outcome and label mapping, verify Turkish/French instruction equivalence, and compare the same canonical instances with a more competent post-trained checkpoint or more direct structured task. Re-establish the same gate on new development data; freeze prompts, dtype, layers, minimum eligible sample and test split before a fresh holdout. Do not select by patch effect. Verify FP32/no-op parity and adequate within-language recovery before causal interpretation. A competent model that yields negligible cross-language recovery relative to positive within-language recovery would challenge H1; the current evidence does not reach that test.
