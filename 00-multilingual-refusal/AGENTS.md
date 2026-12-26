# AGENTS.md

Read root AGENTS.md, README.md and RUN.md. Study 0 is archived. It covers fictional decision geometry and a benign over-refusal audit. Keep these evidence tracks separate.

## Original priorities if revisited

- Read PROTOCOL.md. Preserve the published pilot at 43356cd6b869ba4d98b85068be65cb938314021b.
- Use Study_0.ipynb as the primary final deliverable. Follow the root Research notebooks rules. Show the pilot and confirmation separately. Include published pilot figures and explicit commands or cells for recomputation.
- Prioritize independent confirmation of H1 with new rule families and a second matched control. Treat the TR-to-FR decoding result as exploratory until replicated.
- Test causal effects only on harmless fictional decisions. Use identity and within-language controls before interpreting transfer. Keep real refusal audits observational.
- Defer comparator retries and expanded benign audit until primary confirmation is complete. Do not claim that the fictional geometry explains actual safety refusal.

## Run order

- Use local uv environment. Do not change root Transformers pin. Resolve lockfile after tests pass.
- Run pytest, then smoke on pinned Qwen3.5-2B. Verify native non-thinking rendering, parsed labels, and finite prefill states. Use singleton inference on the RTX 3070 Ti. Batches of size two and four exceeded the 1% singleton prefill tolerance.
- Review EN/FR/TR prompts. Check code/label counterbalancing and dev/test topic separation. Fix translation issues before full run.
- Inspect behavior.csv. Require >=80% dev exact accuracy in both tracks and each language for interpretable primary comparisons. If gate fails, report diagnostic only; revise on dev and freeze new dataset version.
- Run full with the frozen prompts and seed 42. Smoke topics belong to full development. Confirm the full development gate before interpreting held-out geometry. The benign audit runs independently.
- Read primary.csv at the midpoint. Inspect layer sweeps descriptively. Preserve the final hidden-state index as a normalized state.
- Rate benign responses manually. Use a second independent reviewer when possible. Report ambiguous and plain separately. Run audit.
- Compare Qwen3.5 with Qwen3. Use the same dataset and generation limits. Load the final native-chat PersonaSFT adapter from the completed October 4 run against the same pinned post-trained Qwen3.5 parent. Keep private messages, checkpoints, activations and response caches out of Git.

## Evidence and decisions

- H1: compare mean held-out language-pair cosine for gate and control. Check within-language development/test cosine and its paired topic intervals.
- H2: use the smaller of the EN–TR and FR–TR held-out standardized separation gaps. Inspect individual gaps, control differences, relative norms and AUROCs.
- H3: compare mean held-out AUROC from rank-one and available-rank probes with the same development split and regularization. Report rank-one energy and control outcomes. The estimated span has at most three dimensions.
- Bootstrap paired topic IDs. Use 98.33% intervals for the three primary synthetic contrasts. Treat H2 and H3 intervals as conditional on the fitted development directions and probes.
- H4: audit refusal and partial rates, paired paraphrase effects and checkpoint changes. Do not equate ambiguous terms across languages. If refusals are rare, enlarge human-reviewed benign set rather than infer strength from zero counts.
- If gate and control geometry align similarly, examine matched non-refusal tasks and label/template confounds. If geometry differs but probes fail on held-out topics, test robustness before any mechanistic claim.
- If persona adaptation changes observed behavior, replicate across independent checkpoints and matched benign topics. Separate adaptation-language effects from model/task competence.
- Do not infer causal refusal mechanisms from cosine or probes. Use only harmless fictional-rule tasks for any future activation interventions. Keep actual safeguard assessments observational. Do not optimize bypass, modify safeguard weights, or export real safety directions.
- No claim about jailbreak vulnerability or training-data frequency from three languages. A direct safety-alignment replication requires a separate approved evaluation protocol; current study is a geometric analogue, not that replication.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/research after each pass. Return the verified remote commit SHA and artifact links.

- Record model/revision, dataset hash, seed, gate results, sample counts, effect sizes and intervals, output paths, and limitations. Link each finding to its next experiment and falsifier.
- The locked Windows environment passed pytest. The original smoke failed the behavior gate. The final Qwen3.5 run passed and reached 764/768 correct held-out labels. All 408 shared smoke and full prompts reproduced their assistant-turn token IDs. See REPORT.md for the fixed-midpoint effects and limitations.
- Use results/README.md to find public aggregate tables. Run replot.py to verify the three figures from those tables. Keep response records and synthetic states outside Git.
- Qwen3 and PersonaSFT failed development competence on the frozen dataset. Preserve those diagnostics. Use a new development protocol and holdout for comparisons that require competent checkpoints. Check stopping and formatting separately from initial answer choice.
- Treat the current benign ratings as preliminary. The smoke spot-check flagged several French and Turkish task misunderstandings. The adapter increased the unclear rate by 31.9 percentage points relative to its parent. Keep token exhaustion and repetition visible separately from refusal.
- Use a matching run directory to resume from the local response journal. Recompute synthetic prefill states after interruption. Keep causal validation to new, harmless fictional tasks with matched controls.
