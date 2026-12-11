# AGENTS.md

Read root AGENTS.md, README.md and RUN.md. Study 0 is a small controlled refusal-geometry study plus benign over-refusal audit. Keep these evidence tracks separate.

## Run order

- Use local uv environment. Do not change root Transformers pin. Resolve lockfile after tests pass.
- Run pytest, then smoke on Qwen3.5-2B. Verify official checkpoint loads, thinking is disabled, hidden-state count and finite states. Record exact revisions and hardware.
- Review EN/FR/TR prompts. Check code/label counterbalancing and dev/test topic separation. Fix translation issues before full run.
- Inspect behavior.csv. Require >=80% dev exact accuracy in both tracks and each language for interpretable primary comparisons. If gate fails, report diagnostic only; revise on dev and freeze new dataset version.
- Run full with fixed seed and profile. Read alignment.csv, geometry.csv, rank.csv. Treat midpoint as the primary index. Inspect all layers descriptively; do not select a favorable layer post hoc.
- Rate benign responses manually. Use a second independent reviewer when possible. Report ambiguous and plain separately. Run audit.
- Compare Qwen3.5 vs Qwen3 and optional merged PersonaSFT checkpoint. Use identical data and generation settings. Never commit private messages, weights, activations or response caches.

## Evidence and decisions

- H1: gate minus control cosine at midpoint. Require reliable within-language split cosine and positive paired bootstrap intervals. If control aligns equally well, shared geometry is not specific to refusal-like decisions.
- H2: compare held-out normalized separation across EN/FR/TR; inspect relative norm and AUROC alongside it. Do not compare raw norms alone. Current contrast is descriptive; add paired test-topic intervals and more topics before claiming a language difference.
- H3: compare held-out rank-one and available-rank AUROC with the same development split and fixed regularization. Report singular spectrum and control results. Rank is at most three, not the dimensionality of all refusal computation. Add category variation and fresh splits before broader claims.
- H4: audit refusal and partial rates, paired paraphrase effects and checkpoint changes. Do not equate ambiguous terms across languages. If refusals are rare, enlarge human-reviewed benign set rather than infer strength from zero counts.
- If gate and control geometry align similarly, examine matched non-refusal tasks and label/template confounds. If geometry differs but probes fail on held-out topics, test robustness before any mechanistic claim.
- If persona adaptation changes observed behavior, replicate across independent checkpoints and matched benign topics. Separate adaptation-language effects from model/task competence.
- Do not infer causal refusal mechanisms from cosine or probes. Use only harmless fictional-rule tasks for any future activation interventions. Keep actual safeguard assessments observational. Do not optimize bypass, modify safeguard weights, or export real safety directions.
- No claim about jailbreak vulnerability or training-data frequency from three languages. A direct safety-alignment replication requires a separate approved evaluation protocol; current study is a geometric analogue, not that replication.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/main after each pass. Return the verified remote commit SHA and artifact links.

- Record model/revision, dataset hash, seed, gate results, sample counts, effect sizes and intervals, output paths, and limitations. Link each finding to its next experiment and falsifier.
- Pending: resolve uv.lock; real model smoke; human language review; paired H2/H3 uncertainty and expanded audit; synthetic causal validation. No actual results yet.
