# Linguistic-Mechanistic-Interpretability

A series of mechanistic interpretability experiments and research covering the effect of language on internal model understanding.

The main thing i want to examine is whether an LLM does the same computation when given the same problem in different languages, and if there is a difference, how much of it can be explained by the way the languages themselves work vs the way the model was trained. The focus will be Turkish, English and French.

## Planned studies

1. [Cross-lingual logical reasoning](01-cross-lingual-logic/): Do models reuse the same internal mechanisms for logical inference across languages?
2. [Negation and morphology](02-negation-and-morphology/): Does it make a difference to the model that Turkish often expresses negation as part of a word?
3. [Natural language vs symbolic reasoning](03-symbolic-reasoning/): Can we transfer intermediate logical information between natural language and symbolic notation?
4. [Training distribution and latent language](04-training-distribution/): How dependent are these internal representations on the distribution of languages in training?

These are all planned experiments, no results yet. The first study will also provide much of the dataset and evaluation infrastructure for the others.

## Planned tools

- [uv](https://docs.astral.sh/uv/guides/integration/pytorch/) for a single Python environment at the repo root (Python 3.11 to start with, CUDA PyTorch, locked dependencies).
- [PyTorch](https://pytorch.org/) and [Hugging Face Transformers](https://huggingface.co/docs/transformers/) for local inference and activation hooks; [NNsight](https://nnsight.net/) for more involved activation patching. [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) is another option if model support and logit equivalence check out.
- Hugging Face Datasets, SymPy, NumPy, scikit-learn and Matplotlib for datasets, ground truth, probes and analysis.

No finetuning is needed for the initial studies. [PEFT](https://huggingface.co/docs/peft/) could be useful later for the controlled training experiments. Start with 0.6B–2B models in half precision to fit within 8 GB of VRAM.
