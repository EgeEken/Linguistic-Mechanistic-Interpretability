# Study 1: Cross-lingual logical reasoning

> Original study 1. See [03-shared-inference](../studies/03-shared-inference/HANDOFF.md) for current work on `research`.

## Idea

If we give a model the exact same logical problem in Turkish and English, does it internally do the same thing to arrive at the answer? There is already evidence for shared representations of concepts across languages, and for cross-lingual transfer of logical reasoning interventions. What i want to test here is whether intermediate information used in a specific inference can be directly transferred between languages, before the model has all the information needed to answer the question.

## Dataset

Start with generated problems with automatically verifiable ground truth. Each problem is rendered in Turkish, English and French, with a common logical form and the same answer choices.

- Modus ponens, modus tollens, transitivity, and invalid inference patterns (affirming the consequent, denying the antecedent).
- Use separate labels for entailment, contradiction and unknown where relevant. Invalid inference does not mean the conclusion is false.
- Generate counterfactual versions of each problem by changing one premise. Use fictional entities and abstract variables, then test naturalistic paraphrases.
- Start with 500–1,000 underlying problems (not counting translations), split by logical instance and hold out some templates and entities.

Example of a counterfactual pair:

| | Clean | Corrupted |
|---|---|---|
| EN | Ali is at home. | Ali is not at home. |
| FR | Ali est chez lui. | Ali n'est pas chez lui. |
| TR | Ali evde. | Ali evde değil. |

A conditional supplied *after* this premise determines which conclusion follows. Vary the conditional and question so the patched premise cannot by itself predict the answer. Use the same answer labels (A/B/C) in all languages, verify their tokenization and counterbalance their meanings.

[ProofWriter](https://aclanthology.org/2021.findings-acl.317/) could provide a separate evaluation set, with manually checked translations of a small subset and its original proof annotations.

## Hypotheses

H1: Mid-layer cross-lingual patches recover a substantial fraction of the effect of within-language patches. A first candidate equivalence margin is 20% of within-language recovery (to be fixed on development data before testing).

H2: Early-layer transfer between Turkish and English is weaker than between French and English, even on examples matched for prompt length and baseline competence.

H3: Patches of a premise change downstream conclusions as expected when the remaining premises or question change. This effect should exceed patches from unrelated problems with the same answer.

## Experiments

1. Establish baseline accuracy and answer logit margins with [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) (0.6B for quick tests, post-trained checkpoint as a separate comparison if needed). Only interpret patching on tasks the model actually knows how to do.
2. Cache the residual stream at the end of the changed premise, before the rest of the problem. Patch the clean state into the corrupted run of the same model, at each layer and for all 9 source/target language pairs. Use semantic token positions, not absolute token indices.
3. Measure recovery of the clean answer logit margin, relative to the clean and corrupted runs in the target language. Use within-language, same-answer unrelated, same-premise and random-norm-matched patches as controls. Report raw changes too; aggregate before normalization and use paired bootstrap CIs.
4. If there is a clear layer range of interest, examine the attention and MLP outputs within it.

A successful patch at the final answer position alone would be fairly uninteresting, since it could just be copying the answer. Even successful premise transfer would show shared usable information, not necessarily identical full reasoning circuits.

## Preliminary evidence (December 2026)

The reduced CPU pilot on Qwen3-1.7B-Base failed the prespecified 60% development competence gate in English, French and Turkish (25.0%, 27.5%, 22.5%). No held-out continuation was correct in all six clean/corrupt language prompts. The causal hypotheses remain untested. See the [report](REPORT.md) and [executed notebook](cloud-results.ipynb) for results, uncertainty and numerical validation.

## Running the experiment

[Setup, test commands and result files](RUN.md). Start with the smoke run, then the 1.7B pilot. The initial implementation covers the generated benchmark and residual-stream patching; ProofWriter and finer circuit analysis are follow-up experiments.

## Relevant papers

- [Dumas et al. (ACL 2025), Separating Tongue from Thought](https://aclanthology.org/2025.acl-long.1536/): concept and language can be manipulated separately via activation patching in translation tasks.
- [Maraia et al. (EACL 2026), Can Activation Steering Generalize Across Languages?](https://aclanthology.org/2026.eacl-long.125/): English-derived steering improves formal reasoning in other languages. This study would instead focus on instance-specific premise transfer.
- [Anthropic (2025), Tracing the Thoughts of a Large Language Model](https://www.anthropic.com/research/tracing-thoughts-language-model): shared conceptual features in multilingual antonym generation.
- [Zhang & Nanda (ICLR 2024), Towards Best Practices of Activation Patching in Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html): choice of metric and corruption matters when localizing mechanisms.
