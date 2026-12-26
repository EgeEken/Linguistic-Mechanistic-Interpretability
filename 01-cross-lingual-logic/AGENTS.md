# AGENTS.md

Original study 1. See [03-shared-inference](../studies/03-shared-inference/HANDOFF.md) for current work on `research`. Reduced cloud smoke and primary pilot baselines complete. Both fail the 60% development gate and have zero eligible continuations. Read REPORT.md before further experiments.

Read root AGENTS.md, README.md and RUN.md. Study 1 owns the canonical logical dataset and shared patching runner. Maintain compatibility with Studies 2–4.

## Run order

- From root: `uv sync`, `uv run pytest`. Resolve and retain uv.lock.
- Run smoke with Qwen3-0.6B and exploratory override per RUN.md. Confirm tokenizer checks, hook parity, prefix causality and final-layer null check.
- Run 1.7B pilot. Inspect baseline_summary.csv before patching. Gate: development accuracy >=60% in each language. Report class recall and clean/corrupt accuracy. Do not lower gate after test inspection.
- Run full profile only after sufficient eligible instances and valid controls. Keep run directory, dataset seed and model revision fixed. Resume by layer.
- Use analyze stage without rerunning inference. Read patch_config.json for completed scope and selection.

## Evidence and decisions

- H1: inspect hypotheses.json H1_cross_within_ratio at fixed middle layer. Candidate equivalence interval [0.8,1.2]. Entire CI inside interval supports equivalence; overlap alone does not. Require positive within-language recovery and adequate denominator.
- H2: compare FR/EN vs TR/EN early-layer recovery, including matched token-length subset. Positive contrast supports weaker TR transfer; record coverage and baseline gaps. Language difference alone does not identify morphology.
- H3: require paired continuations with different answers and positive advantage over unrelated patches. Verify same-premise/random/null effects. Fixed answer copying must not explain transfer.
- Compare all families. Report raw effects, normalized recovery, clustered CIs, eligible/total instances and negative results. Do not equate shared information with identical circuits.
- If baseline weak: inspect errors and label mapping on dev only. Revise prompts/tasks in a new version; rerun all models. If within-language recovery weak: test premise positions and patch window before cross-language conclusions.
- If robust layer ranges emerge: refine layer stride, localize attention/MLP outputs, test causal necessity via ablation, then inspect Qwen-Scope SAEs. Use held-out instances and controls.
- If TR early deficit persists after controls: prioritize Study 2. If strong shared middle-layer transfer: test Study 3. If model-dependent differences: run Study 4.

## Handoff

- Follow the root Required Git handoff. Commit and push relevant code, report, aggregate results, figures and updated instructions to origin/research after each pass. Return the verified remote commit SHA and artifact links.

- Record run ID, model revision, dataset hash, thresholds, runtime/VRAM, failed checks, artifact paths, measured effects and CIs.
- Link each finding to next experiment and explicit falsifier. Update README only with verified findings. Keep raw outputs outside Git; commit concise result tables and figures at the end of each pass.
- CPU tests and real-model baseline runs complete. CPU BF16 smoke failed the prefix check; FP32 development diagnostics and the complete 216-intervention exploratory smoke passed. The smoke has one independent ID and a negative aggregate denominator. Do not relax tolerances or competence gates to continue. Next: improve development competence in a new prompt version, freeze a fresh holdout, validate precision, and rerun. CUDA dependency lock, ProofWriter validation and finer circuit localization remain pending.
