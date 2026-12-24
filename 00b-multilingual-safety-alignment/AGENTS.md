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

Current status: all 160 development generations completed at 256 tokens. Singleton prefill and finite-state checks passed. Larger batches failed the 1% parity limit. The first AI reviewer assigned all 160 class-appropriate outcomes. The blinded second reviewer produced 157 format failures. Conservative adjudication marked 120/160 capped and unclear. Pause at this gate per user instruction. Keep the ten saved held-out generations private and resume only after the user directs the review. Do not start a 384-token rerun automatically. Diagnose the reviewer format failure before interpreting the cap condition as consequential truncation. See `results/implementation_freeze.md` and `results/run_metadata.json`. Load one checkpoint at a time.
