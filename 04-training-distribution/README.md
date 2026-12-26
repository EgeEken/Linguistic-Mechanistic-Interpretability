# Study 4: Training distribution and latent language

> Original study 4. See [04-training-mixtures](../studies/04-training-mixtures/HANDOFF.md) for current work on `research`.

## Idea

A lot of the previous research on the internal language of LLMs seems to indicate that English plays a special role in their intermediate layers. Is this just a product of the disproportionate amount of English data they are trained on? If we run the same experiments on a model trained specifically for Turkish, would we find a Turkish "pivot" instead?

## Models

| Model | Why this one |
|---|---|
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | General multilingual baseline. |
| [Kumru-2B-Base](https://huggingface.co/vngrs/Kumru-2B-Base) | Turkish-focused model trained from scratch, with a Turkish-oriented tokenizer. |
| [CroissantLLMBase](https://huggingface.co/croissantllm/CroissantLLMBase) | 1.3B, 1:1 English/French pretraining ratio, with intermediate checkpoints and other training mixtures available. |
| [Tiny Aya Base](https://huggingface.co/CohereLabs/tiny-aya-base) | More multilingual-focused comparison including all three languages; 3.35B, optional due to memory and noncommercial weight license. |

Start with the first two. CroissantLLM is useful for English/French, but don't expect it to work well in Turkish. Only compare languages and tasks a model can perform above chance.

## Hypotheses

H1: Qwen's middle-layer logit lens has a higher relative preference for English lexical equivalents than Kumru's, while Kumru has a higher relative preference for Turkish equivalents.

H2: The English/French difference in concept alignment is smaller in CroissantLLM than in the general multilingual baseline, controlling for final-layer performance and lexical tokenization where possible.

H3: Given models with the same architecture, tokenizer and training budget, increasing the Turkish share of otherwise matched data increases Turkish latent lexical alignment and reduces the Turkish/English causal transfer gap.

The first two are comparative hypotheses. Only H3 actually tests the effect of the training distribution itself.

## Experiments

- Replicate the logit lens experiment in *Do Llamas Work in English?* with parallel translation/cloze examples, restricting lexical comparisons to matched single-token targets per tokenizer, frequency-matched where possible. Track target-vs-alternative log odds across layers and compare to a lexical-frequency baseline. English being easier to decode through the unembedding doesn't necessarily mean the model internally reasons in English.
- Run language ID probes and cross-lingual representational similarity with content and templates held out. Then run the logic/negation patching from Studies [1](../01-cross-lingual-logic/) and [2](../02-negation-and-morphology/) within each model. Do not patch raw activations across different models.
- Examine CroissantLLM's intermediate checkpoints, and check whether its released alternative training mixtures offer sufficiently matched comparisons.

The initial code also includes a controlled synthetic language-mixture experiment with small Qwen3 models and a shared word-level vocabulary. Comparing independently trained models is a useful first experiment but not enough to separate language distribution from architecture, tokenizer, scale, training budget and corpus quality. For a more controlled experiment, train small transformers from identical initializations with a shared tokenizer and equal token budgets, varying the EN/TR (or EN/FR) proportions of parallel data. Use multiple seeds and held-out tasks. Matched LoRA adaptation via PEFT could be a cheaper preliminary test, though it would only tell us about finetuning effects, not pretraining.

## Running the experiment

[Setup, run commands and output files](RUN.md). No experimental results yet.

## Relevant papers

- [Wendler et al. (ACL 2024), Do Llamas Work in English?](https://arxiv.org/abs/2402.10588): English lexical alignment in Llama 2's middle layers.
- [Trinley et al. (2025), What Language(s) Does Aya-23 Think In?](https://arxiv.org/abs/2507.20279): a more multilingual model shows alignment with multiple related languages, as opposed to a single English pivot.
- [Zhao et al. (2025), When Less Language is More](https://arxiv.org/abs/2505.15257): ablating language-specific representations can improve multilingual reasoning.
- [CroissantLLM (2024), model card and paper](https://huggingface.co/croissantllm/CroissantLLMBase): bilingual pretraining with released checkpoints and alternative data mixtures.
