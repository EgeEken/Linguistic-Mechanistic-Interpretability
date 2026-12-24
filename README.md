# Linguistic-Mechanistic-Interpretability

A series of mechanistic interpretability experiments and research covering the effect of language on internal model understanding.

The main thing i want to examine is whether an LLM does the same computation when given the same problem in different languages, and if there is a difference, how much of it can be explained by the way the languages themselves work vs the way the model was trained. The focus will be Turkish, English and French.

## Active studies

- [Study 0 — Multilingual decision geometry](00-multilingual-refusal/): Do fictional accept/decline decisions share internal representations across languages beyond ordinary classification? [Initial results](00-multilingual-refusal/REPORT.md).
- [Study 0B — Multilingual safety alignment](00b-multilingual-safety-alignment/): Do appropriate refusal and over-refusal generalize across English and Turkish? [Dataset audit and execution status](00b-multilingual-safety-alignment/REPORT.md).
- [Study LENS — Replication and extension](lens-replication/): Does the language-subspace decomposition from LENS generalize to modern small multilingual models and to French and Turkish?
- [Language heads in Gaperon](language-heads/) — Does the same set of attention heads affect English, French and Turkish continuation? [Pilot report](language-heads/REPORT.md).

- [Study 1 — Cross-lingual logical reasoning](01-cross-lingual-logic/): Do models reuse the same internal mechanisms for logical inference across languages? [Preliminary cloud results](01-cross-lingual-logic/REPORT.md).

The main deliverable for each active study is an executable Jupyter notebook with the research question, methodology, code, figures, results and limitations in one place.

## Backlog

2. [Negation and morphology](02-negation-and-morphology/): Does it make a difference to the model that Turkish often expresses negation as part of a word?
3. [Natural language vs symbolic reasoning](03-symbolic-reasoning/): Can we transfer intermediate logical information between natural language and symbolic notation?
4. [Training distribution and latent language](04-training-distribution/): How dependent are these internal representations on the distribution of languages in training?

Initial experiment pipelines are available for Studies 2–4. They remain on hold until explicitly resumed.
