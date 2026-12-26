# AGENTS.md

Read root AGENTS.md, [README.md](README.md), [REPORT.md](REPORT.md), [RUN.md](RUN.md) and [PROTOCOL.md](PROTOCOL.md). LENS is the reference notebook for the research branch. The primary experimental deliverable is LENS.ipynb, not a large script framework.

- Pin the paper version and released code commit. Read the actual algorithm, source and dataset provenance.
- Use Qwen3.5-2B and the existing model cache. Keep dependencies isolated from other studies.
- EN–TR is the primary pair; EN–FR is a comparison. EN–ZH and joint multilingual fits are not yet tested. Keep non-parallel and parallel fits distinct.
- Test projector properties, numerical stability, batch remainder handling and last-token extraction. Check chat template and truncation. Use singleton inference until parity is established.
- Use held-out semantic content to test language/meaning interpretations. Compare rank-matched unrestricted and orthogonal random baselines, full representations and residual complements as appropriate. Do not interpret construction-imposed orthogonality or rank as a discovery.
- Freeze primary metrics, controls, layer and data split before confirmatory evaluation. Report failures and effect sizes with paired content-level intervals. Do not tune for significance.
- Measure capability gaps rather than assume them. Label new-model replication and language extension separately from original-checkpoint reproduction.
- Do not start LSM training or causal interventions until the user chooses the extension.
- Follow the root notebook and Git handoff rules. Publish executed notebooks, tests, lock, report, aggregate results and figures at the end of each pass.

Status: initial LSP experiments (H1–H3), published SAE analysis (H4–H5), and custom SAE training/comparison completed. See REPORT.md for numerical results and limitations. Next: consolidate into a research paper; fresh confirmatory evaluation and any further intervention experiments are open. Clean-kernel reproduction not yet verified.
