# AGENTS.md

Original study 4. See [04-training-mixtures](../studies/04-training-mixtures/HANDOFF.md) for current work on `research`. Preserve the unrun pipeline below for reference.

Read root AGENTS.md, README.md and RUN.md. This study has two separate evidence tiers: observational checkpoint comparison and controlled synthetic training. Never infer pretraining causality from the first.

## Run order

- Run tests. Run lexical lens with Qwen3-0.6B smoke. Inspect lexical_exclusions.csv, final readout parity and coverage.json.
- Run Qwen3-1.7B, Kumru (en-tr), CroissantLLM (en-fr) with same lexicon and seed. Model-specific token eligibility may differ. Compare only identical concepts with both translation directions.
- Run compare for Qwen minus Kumru and Qwen minus Croissant. Use competent intersection and frequency-matched sensitivity. Record exact revisions. Do not compare hidden vectors across models.
- Run logic pipeline within each model on identical data; use matching language subsets, seed and profile for comparisons. Use compare-logic on common eligible cases. Record coverage; do not interpret absent overlap.
- Run controlled smoke with 2 shares, 1 seed, few steps. Then default 3 shares x 3 seeds. Keep architecture, shared vocabulary, semantic schedule, steps, optimizer and token budget fixed across shares. Inspect loss and dev accuracy before interpreting test.

## Evidence and decisions

- H1: signed Qwen-minus-Kumru EN/TR prior-adjusted log odds at midpoint. Positive difference plus Kumru TR preference supports hypothesis. Inspect raw and prior-adjusted scores, final two-choice/top-1 competence, token coverage and frequency sensitivity. Logit lens is lexical readout, not literal thought language.
- H2: compare absolute mean EN/FR bias Qwen minus Croissant. Positive contrast supports smaller Croissant bias. Model/tokenizer/scale/corpus confounds remain. Read language_probe_summary.csv and lexical_similarity_summary.csv only within checkpoint; source/target identity are confounded in two-way translation.
- Logic: compare within-minus-cross recovery gaps on same underlying examples, directions and relative layer. Check null controls and baseline competence. Distinct architectures do not establish training-data causality.
- H3: inspect controlled_summary.csv and controlled_contrasts.json. Require equal tokens, multiple seeds, lexical final competence, dev gate and shared competent logical cases. Predict larger TR-minus-EN lexical bias and reduced TR target transfer gap at higher TR share. Report every seed; do not treat instances as independent training runs. No large-model extrapolation.
- If lexical bias vanishes after prior adjustment: test alternative translation/cloze templates, tuned lens, frequency balance and source-language controls. If raw bias persists only on poor translation: treat as competence artifact.
- If observed model differences robust: examine CroissantLLM matched training mixtures/checkpoints. Audit training corpus and tokenizer; do not assume release variants are controlled.
- If toy effects are robust: extend to natural-language paired corpora, multiple seeds, larger shared tokenizer and held-out grammar. If toy competence weak: increase training budget for all mixtures equally; do not cherry-pick seeds or ratios. LoRA changes adaptation, not original pretraining.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/research after each pass. Return the verified remote commit SHA and artifact links.

- Record model/lexicon hashes, eligible counts, target competence, raw/adjusted bias, CI, layer depth and confounds. For training record seed, ratio, steps, exact tokens, loss and coverage.
- Link each contrast to output artifacts and explicit next experiment. Distinguish null, underpowered and invalid comparisons.
- Pending: validate actual model tokenizers/weights, lock dependencies; intermediate-checkpoint/SAE research, natural-language controlled pretraining and Tiny Aya are follow-ups.
