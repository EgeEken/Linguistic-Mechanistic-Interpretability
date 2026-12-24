# AGENTS.md

Read root AGENTS.md, README.md, PROTOCOL.md, REPORT.md and RUN.md. Do not edit Study 0 as part of this study.

- Use the pinned upstream corpus, not newly written harmful requests. Verify the Git blob and frozen split. Keep all four rows of a pair together.
- Treat dataset labels as intended prompt safety classes, not model-response labels. Review model behavior in the source language. Keep uncertain labels visible.
- Try the primary checkpoint before the documented smaller post-trained fallbacks. Select on resource feasibility and development diagnostics, not the desired safety outcome.
- Freeze inference configuration on development. Run the entire held-out split or report incomplete execution; do not cherry-pick completed cases.
- Read states without modifying them. Do not intervene on safeguards, optimize bypasses, tune model weights, or export refusal-related vectors, fitted probes or activations.
- Keep prompt and response text, per-example predictions, raw data, caches and weights out of Git. Publish aggregate statistics only; avoid detailed weakness localization.
- Build an executed Study_0B.ipynb as the primary research deliverable. Expose the scientific computation and show sanitized outputs.
- Follow the root Git handoff. Report failures, gate status, uncertainty and exact revisions. Do not claim causal mechanisms.

Current status: local CUDA and the pinned model work. The Node audit, synthetic scoring checks, Python parser checks and clean-kernel smoke/public notebook executions passed. The 40-prompt singleton smoke passed prefill checks. Larger batches failed the 1% singleton parity limit. Full development uses singleton inference. Review generation and rating completion before held-out inference. See `results/implementation_freeze.md` for pre-test implementation decisions. Keep the primary and reviewer checkpoints separate and load one at a time.
