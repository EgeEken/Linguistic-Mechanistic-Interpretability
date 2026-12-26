# 04 · Does training exposure explain a language preference?

Help me work through [this study](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research/studies/04-training-mixtures) on the [research branch](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research). I run Jupyter locally on an RTX 3070 Ti laptop with 8 GB VRAM and 32 GB RAM. Guide me one small experiment at a time, as in [LENS](../../lens-replication/LENS.ipynb). Check the current files, [repo instructions](../../AGENTS.md) and [illustrated plan](../Turkish_LLM_Research_Plan.pdf) first. My local outputs may be ahead of GitHub. Start from the last result I share, or the first step below if we are starting fresh.

## First session

Start with the measurement. When a model correctly completes a Turkish sentence, is the English word for the same concept easier to read out halfway through the model? Does that pattern survive a correction for ordinary word preference?

The [original study](../../04-training-distribution/README.md) contains proposals and an [initial lexicon](../../04-training-distribution/lexicon.tsv). No training-mixture result is established. Use one competent checkpoint at a time. Start a notebook with a handful of unambiguous concepts and matched completions in both languages.

| Question | Expected | Translation | Same-language foil |
| --- | --- | --- | --- |
| Hangi hayvan miyavlar? | kedi | cat | köpek |
| Which animal meows? | cat | kedi | dog |

Inspect natural completions with me. Use a frame appropriate to the checkpoint. Ask for one lowercase word in the question language. On a base model, try a matched completion frame with examples. Check leading spaces at the actual answer boundary.

## Milestones and predictions

1. **Can we measure it?** Inspect real completions, target and foil probabilities, spaces, casing and token splits in context. Record coverage and exclusions. Start the layer comparison with both words represented by one token. Show how that restriction changes the concept list. Check the final readout reproduces the model’s actual final logits. Applying the final normalization twice can create a false discrepancy.
2. **Does a midpoint effect survive a better control?** For each prompt, apply the model’s final normalization and output head to an intermediate residual. Compute `English logit − Turkish logit` for the two translations. Compare with the same difference under a neutral frame in the same prompt language. Subtract the neutral difference. Plot raw and adjusted scores by layer, separately for Turkish and English prompts. An apparent English preference that disappears after adjustment depends on the readout or baseline.
3. **What generalizes?** Choose the midpoint, neutral frames, competence rule and exclusions on development. Confirm on new concepts with paired intervals over concepts. If the result survives alternative frames and frequency checks, compare Qwen and Kumru on the common competent concepts. Compare scores within each model first. Keep CroissantLLM for English–French comparisons. Never transplant states between checkpoints.

## When to ask about training

A cross-model difference mixes exposure, tokenization, architecture and scale. Only pursue a causal test if the first measurement is informative. Look for documented matched checkpoints. Otherwise consider small controlled runs that vary only Turkish share while matching architecture, tokenizer, semantic schedule, steps and token budget across paired seeds. Predict whether increasing Turkish share reduces the adjusted English preference and separately improves a validated Turkish inference task. Report each seed and model competence. Toy-model evidence applies to that training setup.

If prompt changes dominate, investigate that discrepancy before spending GPU time on training. A lexical readout alone cannot identify the language a model reasons in.

[Wendler et al.](https://arxiv.org/abs/2402.10588) motivate lexical readouts. [Bayazit et al.](https://aclanthology.org/2026.findings-emnlp.504/) motivate checking the measurement. [CroissantLLM](https://arxiv.org/abs/2402.00786) offers a bilingual comparison.

## Working together

Explain the prediction before giving me the next short cell. Let me run it. Follow surprises if a small check could distinguish two explanations. Tell me what would change your mind. Log changes on development data and reserve fresh examples for confirmation. If the task fails, show the errors and diagnose the failure. Keep the notebook readable. Finish with measured evidence, limits and a short visual results PDF, even for a null result. Keep any published work on `research`.
