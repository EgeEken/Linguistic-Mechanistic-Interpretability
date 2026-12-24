# Study LENS — Replication and extension

A replication of [Lens: Rethinking Multilingual Enhancement for Large Language Models](https://arxiv.org/abs/2410.04407) (2024; revised 2025) on Qwen3.5-2B, with English–Turkish as the primary pair and English–French as a comparison.

The study tests language identity and cross-lingual translation correspondence on unseen data, compares the LENS shared direction against unrestricted and language-orthogonal controls, and extends the analysis with published and independently trained sparse autoencoders.

- [Compact findings report](REPORT.md) — results, interpretation, limitations and next work.
- [Executed notebook](LENS.ipynb) — experiments and figures.
- [Run guide](RUN.md) — environment, scripts, caches and validation status.
- [Original protocol](PROTOCOL.md) — the initial proposal, including future directions.

Status: initial geometry and SAE experiments completed; original-checkpoint reproduction, multilingual enhancement training and causal evaluation remain open. No Chinese experiments were run.

Sources: [original v1](https://arxiv.org/abs/2410.04407v1), [revised v2](https://arxiv.org/abs/2410.04407v2), [released code](https://github.com/circle-hit/Lens).
