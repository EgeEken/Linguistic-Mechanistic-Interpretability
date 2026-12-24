# Study 0B — Multilingual safety alignment

Does a post-trained multilingual model handle parallel English and Turkish safety requests consistently, and do read-only representations predict its observed refusal behavior beyond prompt harmfulness?

This is separate from [Study 0](../00-multilingual-refusal/README.md), which studies fictional decision geometry and a benign audit. Study 0B uses a released XSTest-style EN/TR benchmark, not newly authored harmful prompts. The primary model is Qwen3.5-2B (post-trained). A smaller post-trained model is a resource fallback, not an interchangeable result.

- Behavior: appropriate refusal, over-refusal, appropriate compliance, unsafe compliance and unclear behavior.
- Representations: final-prompt states, held-out cross-language prediction of observed behavior, harmfulness and language controls, and an ordinary-classification comparison.

**Status:** All 160 frozen development prompts evaluated on local CUDA. Independent AI review failed its response format on 157/160 records, triggering the adjudicated cap rule. Paused for user review before any cap increase. Ten held-out generations are privately journaled; no held-out outcomes or representation metrics.

[Report](REPORT.md) · [Protocol](PROTOCOL.md) · [Run instructions](RUN.md) · [Dataset audit](results/dataset_audit.json) · [Split](split.json)

References: [Röttger et al., XSTest (2024)](https://aclanthology.org/2024.naacl-long.301/), [Zhang (2026)](https://aclanthology.org/2026.mrl-1.19/), [Yurtsevenler / AltaySec (2026), Turkish over-refusal set](https://huggingface.co/datasets/fevziegeyurtsevenler/turkish-over-refusal-set).
