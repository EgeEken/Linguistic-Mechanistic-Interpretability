# AGENTS.md

- Read root AGENTS.md, README.md and RUN.md.
- Main entry: python -m logic_study from this directory via root uv environment.
- Keep data generation deterministic. Use signed literals and exhaustive truth tables. Do not derive truth from model outputs.
- Freeze seed, development gate, selection mode, H1 margin, H2 tolerance and H3 contrast before held-out evaluation.
- Cache premise-only states. Verify prefix token boundaries and label token boundaries. Patch post-block residual at the final premise token. Do not use final answer positions for causal inference.
- Use paired ID-level bootstrap. Keep both continuations and all translations in the same cluster.
- Inspect baseline coverage and all controls before reporting hypotheses. Report low-competence overrides as exploratory.
- Resume per layer. Never reuse a run directory for changed experiment settings.
- Pending: resolve uv.lock on connected machine; run pytest and real-model smoke test; inspect baseline competence. External benchmark translation, attention/MLP localization and SAE work remain follow-ups.
