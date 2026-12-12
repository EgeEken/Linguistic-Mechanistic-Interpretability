# AGENTS.md

Read root AGENTS.md, README.md and PROTOCOL.md. Study LENS is active. The primary deliverable is LENS.ipynb, not a large script framework.

- Pin the paper version and released code commit. Read the actual algorithm, source and dataset provenance.
- Implement inference-only LSP first. Use Qwen3.5-2B and the existing model cache. Keep dependencies isolated from Studies 1-4.
- Start with EN/ZH. Extend to EN/ZH/FR/TR. Keep non-parallel and parallel fits distinct.
- Test projector properties, numerical stability, batch remainder handling and last-token extraction. Check chat template and truncation. Use singleton inference until parity is established.
- Use held-out semantic content to test language/meaning interpretations. Compare rank-matched random baselines, full representations and residual complements. Do not interpret construction-imposed orthogonality or rank as a discovery.
- Freeze primary metrics, controls, layer and data split on development. Report failures and effect sizes with paired content-level intervals. Do not tune for significance.
- Measure capability gaps rather than assume them. Label new-model replication and language extension separately from original-checkpoint reproduction.
- Do not start the LSM training extension until the geometry results are reviewed and the user chooses it.
- Follow the root notebook and Git handoff rules. Publish the executed notebook, tests, lock, report, aggregate results and figures at the end of each pass.

Status: protocol proposal only. No notebook, dependencies, datasets or experiments implemented yet. Next: verify original sources, implement the LSP notebook and freeze validation design.
