# AGENTS.md

Original study 3. See [03-shared-inference](../studies/03-shared-inference/HANDOFF.md) for current work on `research`. Preserve the unrun pipeline below for reference.

Read root AGENTS.md, README.md and RUN.md. Use Study 1 logical forms. Keep ASCII and Unicode separate. Symbolic prompts retain English scaffolding; do not call them language-free.

## Run order

- Test canonical equivalence across all five formats. Run 0.6B smoke with exploratory override.
- Run Qwen3-1.7B pilot. Optionally supply Study 1 dataset.json via --source-data. Preserve IDs and labels exactly.
- Inspect baseline by format/family. If symbolic competence fails, adjust notation legend/demos on dev in new dataset version. Do not tune on held-out.
- Run representations stage for held-out polarity probes, matched-vs-unrelated cosine and RSA. Use fixed dev centering and probe hyperparameters.
- Run patch stage on paired eligible continuations. Compare all 25 ordered format pairs; use within-format, same-premise, unrelated and norm-matched controls. Run full profile only after pilot.
- Run analyze independently to update hypotheses.json. Do not mix output directories across format subsets.

## Evidence and decisions

- H1: inspect similarity_summary.csv, rsa.csv and H1_matched_minus_control at fixed middle layer. Require matched-vs-control advantage; report control coverage/length gaps. RSA is descriptive. A shared identifier may drive similarity.
- H2: inspect cross_format_probes.png and H2 directional CIs. Require above-chance polarity transfer on held-out IDs/templates in both directions. Within-format probes must work. Probe decodability is not causal use.
- H3: inspect both directional transfer-minus-unrelated and paired minimum advantage; require positive effects for different answers from identical premise prefix, plus credible within-format recovery. Report all controls, denominator, eligibility and complete layers.
- If symbolic transfer works but natural-language transfer differs: compare ASCII vs Unicode, holdout symbol names, change scaffolding language, test matched length; separate notation familiarity from format effects.
- If cosine/probes positive but patches fail: test representation subspace alignment or positions on dev. Do not claim shared mechanism.
- If both directions transfer: extend to arithmetic expressions vs word problems, unseen operators and rule sets. Test same answer-matched controls and patch before operation is determined.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/research after each pass. Return the verified remote commit SHA and artifact links.

- Record canonical dataset hash, source dataset path, format subset, notation/scaffold, model revision, CIs and run coverage.
- Link each H1–H3 result to its files and next falsifiable experiment. No results until local run completes.
- Pending: real-model validation; scaffold-language and matched-rule interventions, arithmetic extension.
