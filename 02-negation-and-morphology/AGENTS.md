# AGENTS.md

Original study 2. See [01-case-and-roles](../studies/01-case-and-roles/HANDOFF.md) and [02-negation](../studies/02-negation/HANDOFF.md) for current work on `research`. Preserve the unrun pipeline below for reference.

Read root AGENTS.md, README.md and RUN.md. Reuse Study 1 causal engine. Keep language/construction separate from model identity.

## Run order

- Run tests from root. Inspect negation_data.VERBS and generated examples. Validate Turkish/French templates manually before data freeze.
- Run 0.6B smoke (inference, all formats, exploratory). Check offsets, label boundaries, prefix causality and null patch.
- Run Qwen3-1.7B polarity and inference pilots in separate directories with same seed and sizes. Use end-of-premise position first. Inspect polarity_accuracy.csv, baseline_summary.csv, probe_summary.csv and fragmentation_regression.json.
- Run inference patch sweep only after competence gate. Use --position focus in separate directory to localize the last negation-marker token (negative) vs verb token (affirmative). Treat unequal positions as exploratory.
- Run Kumru with tr_suffix/tr_degil. Use same task, seed, profile and position as Qwen. Run analyze --compare <Kumru run dir> from Qwen directory settings for H3.
- Scale to full profile after confirming coverage; retain both correct-selected and explicitly exploratory all-case sensitivity runs.

## Evidence and decisions

- H1: inspect cross_within_ratio.csv at early/middle layers and hypotheses.json control contrasts. Require positive transfer over unrelated/same-premise/random controls. Cross-language polarity probe transfer is descriptive; causal convergence requires patches. Compare tr_suffix vs tr_degil within TR. Constructions are not perfectly matched (nominalization and word order).
- H2: inspect regression of negative suffix errors on overlapping verb-token count and marker-boundary crossing. Adjust for wordfreq Zipf proxy, length, tense, verb and family. Check coefficient identifiability, CIs and number of held-out verbs. Do not interpret collinear estimates. Do not claim tokenizer causality from association.
- H3: use model_comparison.json on identical negative Turkish rows. Qwen-minus-Kumru positive error-slope contrast supports H3 only if both estimates identifiable and models competent. Report model/tokenizer confounds.
- If polarity decoding high but inference poor: inspect late attention/MLP contribution on error vs correct controls; test targeted suppression and check affirmative performance. Do not infer failure from probe alone.
- If marker focus differs but sentence-end transfer converges: add matched non-negation edits, inspect word/marker positions, test alternate tokenizers or paraphrases.
- If no fragmentation association: examine scope/tense/lexical confounds; do not search thresholds on test. Replicate with more verbs/templates. Probe and regression use held-out verbs, but limited lexical types.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/research after each pass. Return the verified remote commit SHA and artifact links.

- Report task, construction, tokenizer offsets, model revision, sample counts, CIs, patch coverage and all controls. Link plots/CSV to specific hypothesis.
- Record whether next step is better templates, more verbs, position refinement or component ablation. State expected effect and falsifier.
- Pending: real-model validation, larger human-reviewed templates, matched non-negation edits, component-level ablation. Do not report unrun results.
