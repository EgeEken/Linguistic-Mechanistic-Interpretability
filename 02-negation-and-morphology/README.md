# Study 2: Negation and morphology

> Original study 2. See [01-case-and-roles](../studies/01-case-and-roles/HANDOFF.md) and [02-negation](../studies/02-negation/HANDOFF.md) for current work on `research`.

## Idea

Negation is a fairly simple logical operation but the way it is expressed is quite different across these languages. For example:

- EN: He did **not** come.
- FR: Il **n'**est **pas** venu.
- TR: Gel**me**di.

In Turkish, verbal negation is generally a suffix (-ma/-me, with other surface forms depending on the construction). French and English often express it through separate grammatical elements. The interesting part is whether the model has to do a different computation to extract the same logical information, and at what point that difference stops mattering.

## Dataset and models

Generate affirmative/negative pairs in all three languages, with varying verbs, tenses and subjects. Also include Turkish constructions with *değil* (separate negation marker) and semantically equivalent paraphrases where possible. E.g. "Ali geldi" / "Ali gelmedi", and separately "Ali evde" / "Ali evde değil". Compare across matched predicate types where possible, since verbal and nominal negation aren't interchangeable.

Two tasks: identify the polarity of a proposition, and use that proposition in a subsequent inference. Start with simple explicit negation; scope, double negation and more complex constructions can come later.

Use [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) and [Kumru-2B-Base](https://huggingface.co/vngrs/Kumru-2B-Base), the latter a Turkish-focused model with its own tokenizer. Keep model and prompt revisions fixed within each comparison.

## Hypotheses

H1: Verbal suffix negation in Turkish and separate negation in English/French produce different early-layer patching profiles, but later representations of polarity transfer across languages nearly as well as within a language.

H2: The amount of token fragmentation and alignment with the negation morpheme predicts negation errors or changes the layer/position of the causal effect, even after accounting for word frequency proxies and length.

H3: Kumru is less sensitive to fragmentation in Turkish negation-dependent inference than Qwen. If both have similar sensitivity, or Kumru is more sensitive, this hypothesis is not supported.

## Experiments

- Record token boundaries and their alignment with manually annotated morphemes. The bold segments above are morphemes, not necessarily tokens.
- Train layer-wise linear polarity probes, with verbs and templates held out. Measure within-language and cross-lingual probe transfer. A probe decoding polarity doesn't imply the model uses it.
- Patch affirmative/negative states at the end of a proposition and test their effect on downstream inference, using the metrics and controls from [Study 1](../01-cross-lingual-logic/). Also compare positions around the negation marker and matched non-negation edits.
- If models correctly encode negation but still make inference errors, test whether suppressing late attention outputs improves those errors while preserving affirmative controls.

Compare negation constructions within Turkish as well as across languages. Comparing Kumru to Qwen alone can't tell us whether differences come from the language, tokenizer or pretraining.

## Running the experiment

[Setup, run commands and output files](RUN.md). No experimental results yet.

## Relevant papers

- [Zhou et al. (ICML 2026), How Language Models Process Negation](https://proceedings.mlr.press/v306/zhou26bq.html): models can represent negation correctly internally while later attention promotes shortcuts. The authors find both suppression and construction mechanisms in Mistral and Llama. This is probably the most directly relevant paper for this study.
- [Başar & Bisazza (SIGTURK 2026), A Morphology-Aware Evaluation of Turkish Syntax in Large Language Models](https://aclanthology.org/2026.sigturk-1.9/): Turkish syntactic competence and tokenizer alignment with morphological boundaries.
- [Dumas et al. (ACL 2025), Separating Tongue from Thought](https://aclanthology.org/2025.acl-long.1536/): methodology for transferring semantic information between languages.
