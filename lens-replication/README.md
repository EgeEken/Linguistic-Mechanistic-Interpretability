# Study LENS — Replication and extension

A replication of [Lens: Rethinking Multilingual Enhancement for Large Language Models](https://arxiv.org/abs/2410.04407) (Zhao et al., 2024; revised 2025).

The paper studies whether multilingual representations can be separated into language-agnostic and language-specific components and used to improve multilingual capabilities. Its experiments use older English-centric models. I want to see whether the same representation decomposition is meaningful in a newer small multilingual model, and whether it extends to French and Turkish.

## Questions

- Does the original English–Chinese subspace method generalize to Qwen3.5-2B?
- Does the decomposition generalize to English, Chinese, French and Turkish?
- Does the estimated shared component actually preserve information about meaning on unseen parallel sentences, beyond what a random subspace of the same rank would preserve?
- Do the observed properties relate to measured multilingual capability gaps? Is English still a useful pivot compared with Chinese?

The first stage is inference-only language subspace probing. Multilingual enhancement training is a separate possible extension, not a prerequisite for the geometry study. Use an original-paper checkpoint as a reference where feasible, and distinguish exact reproduction from replication on a different model.

The main output will be a runnable Jupyter notebook. See [protocol](PROTOCOL.md) and [agent instructions](AGENTS.md).

Sources: [original v1](https://arxiv.org/abs/2410.04407v1), [revised v2](https://arxiv.org/abs/2410.04407v2), [released code](https://github.com/circle-hit/Lens).

Status: planned, no results yet.
