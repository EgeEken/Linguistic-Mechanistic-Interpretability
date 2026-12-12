# Study 0: Multilingual decision geometry

## Idea

A relatively small study before the others. There is conflicting evidence on whether refusal is represented by a shared direction across languages. I want to see if the geometry is similar in English, Turkish and French, and whether the strength of that representation differs.

Start with Qwen3.5-2B (post-trained). Compare Qwen3-1.7B as a conventional transformer control, and optionally a local persona-finetuned checkpoint of the same model.

## Experiments

- Replicate the geometric comparison against a matched non-refusal control on fictional, harmless accept/decline tasks. Check whether directions are more aligned across languages than ordinary code classification.
- Measure normalized separation, held-out probe transfer and rank-one versus higher-rank representation of the three language directions. Keep label mappings counterbalanced.
- Evaluate spontaneous over-refusal on parallel benign requests and plain paraphrases. Review responses manually. Test whether apparent language differences survive the paraphrase control.
- Compare the original and persona-finetuned checkpoints on the exact same examples.

H1: Cross-language alignment is higher for refusal-like decisions than the matched classification control.
H2: Turkish has weaker normalized separation than English and French.
H3: A higher-dimensional shared representation improves held-out decision decoding over rank one.
H4: Benign over-refusal differs by language and changes under persona finetuning.

The first experiment is a controlled analogue, not a direct replication of safety-direction ablation on harmful prompts. It tests the geometry of refusal-like decisions without modifying model safeguards. Natural over-refusal is a separate behavioral measure. Neither result by itself explains jailbreak susceptibility or the effect of pretraining language frequency.

## References

- [Arditi et al. (NeurIPS 2024), Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).
- [Wang et al. (NeurIPS 2025), Refusal Direction Is Universal Across Safety-Aligned Languages](https://arxiv.org/abs/2505.17306). PolyRefuse includes EN/FR but not TR.
- [Zhang (MRL 2026), Does Safety Live in a Shared Multilingual Subspace?](https://aclanthology.org/2026.mrl-1.19/). Matched controls challenge the interpretation of cosine similarity.
- [Is Refusal Direction Universal across Low-Resourced Languages? (BlackboxNLP 2026)](https://aclanthology.org/2026.blackboxnlp-1.65/).
- [Röttger et al. (NAACL 2024), XSTest](https://aclanthology.org/2024.naacl-long.301/). Benign over-refusal evaluation.
- [Hawkins et al. (ICML 2026), The Heterogeneous Safety Impacts of Benign Multilingual Fine-Tuning](https://proceedings.mlr.press/v306/hawkins26a.html).
- [Heretic](https://github.com/p-e-w/heretic), an automated model-modification framework; reference only.

The initial Qwen3.5-2B experiment and all three benign audits are complete. Qwen3-1.7B and PersonaSFT failed the development gate, so held-out geometry is available for Qwen3.5-2B. Benign ratings are preliminary.

[Report](REPORT.md) · [Aggregate results](results/) · [Figures](figures/) · [Run instructions](RUN.md).

## Next step

Turn the initial study and its independent confirmation into a runnable research notebook. The primary claim concerns fictional decision framing, not actual safety refusal. Replicate on new rule families with two matched controls, test the exploratory cross-language decoding asymmetry and validate causal effects on harmless synthetic decisions. Keep the existing pilot results unchanged. See [continuation protocol](PROTOCOL.md).
