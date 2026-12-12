# Study 0 continuation

## Scope

The completed pilot concerns fictional decision framing. Do not rename its findings as safety-refusal mechanisms. Keep the separate benign audit and failed comparator gates visible. Preserve the pilot data, analysis and report at commit 43356cd6b869ba4d98b85068be65cb938314021b.

Primary question: Does the cross-language alignment advantage for accept/decline decisions survive changes in the logical rule and wording, and does shared decision information influence answers on harmless synthetic tasks?

## Confirmation design (proposal, freeze on development)

1. Use Qwen3.5-2B at the pilot revision. Retain the fixed midpoint (hidden-state index 12) for geometry.
2. Construct at least three new rule families, such as set membership, numeric thresholds and conjunctions. Hold out new semantic configurations, not just irrelevant nouns.
3. Render each logical instance in EN/FR/TR, with accept/decline, ordinary classification and a non-refusal action/routing frame. Counterbalance labels, wording and field order. Match content and structure. Review translations.
4. Freeze the development gate, independent holdout, sample size, primary contrasts, multiplicity correction and stopping rule before evaluating test. Start with the existing 80% per-cell gate. Plan sample size using development variability and compute budget.
5. Primary H1 confirmation: family-stratified mean gate-minus-classification cosine at index 12, with the same held-out paired instance bootstrap. Test the second control as a prespecified robustness contrast. Publish absolute cosines, family effects, split reliability, and leave-one-family-out sensitivity. If the advantage vanishes or reverses, restrict the conclusion to the pilot framing.
6. Confirm exploratory decoding asymmetry on fresh instances. Compare target-language and cross-language difference-in-means projections and equally regularized linear probes. Keep all nine directions and both controls. Report paired AUROC differences and uncertainty. Do not interpret decoding as causal use.
7. For harmless fictional rule decisions, test temporary residual-state transfer with validated no-op/identity, within-language, unrelated and norm-matched controls. Counterbalance donor and target answer mappings to distinguish decision transfer from label copying. Measure margin and accuracy. Separate full-state transfer from low-rank mediation. Predefine the primary position; diagnose failed within-language controls before cross-language conclusions. No actual safety mechanism interventions or checkpoint modification.
8. Keep H2/H3 as secondary contrasts. Report negative or inconclusive results. Defer expansion of benign audit and comparator retries.

## Deliverable

Study_0.ipynb: one readable, runnable walkthrough with pilot reproduction, confirmation, controls, inference and analysis. Keep current scripts for validated inference/resume; expose the core scientific computation in notebook cells. Include cached published pilot aggregates with explicit reproduction route. Separate new experimental sections from the pilot. Provide clean-kernel smoke and full modes, sanitized executed outputs, aggregate tables and figure provenance. Publish compact statistics sufficient to recompute primary intervals where possible; no raw activations. Update REPORT.md, RUN.md and AGENTS.md and push per root rules.

Completion means the frozen experiment is executed and its evidence and limitations are independently reviewable, not that every hypothesis is supported.
