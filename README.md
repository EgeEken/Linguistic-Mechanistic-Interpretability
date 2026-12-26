# How do language models reason in Turkish?

I want to understand how a model gets from Turkish words and suffixes to an answer, and which of those computations carry over to English and French.

[Read the illustrated research plan](studies/Turkish_LLM_Research_Plan.pdf) · [Open the first notebook](studies/01-case-and-roles/Case_and_roles.ipynb) · [Local setup](studies/01-case-and-roles/RUN.md)

## Start with one event

| Sentence | Who pushed? | Who was pushed? |
| --- | --- | --- |
| Doktor pilot**u** itti. | doktor | pilot |
| Doktor**u** pilot itti. | pilot | doktor |

The nouns stay in place. Moving the ending reverses the roles. Can we change both answers by swapping a single internal state **before the model sees the question**? Can a later rule use that same information to produce a new answer?

## Studies on `research`

| Study | Question | Start a new chat | Status |
| --- | --- | --- | --- |
| 01 · Case and roles | Where does the model use information about who did what? | [Handoff](studies/01-case-and-roles/HANDOFF.md) | [Starter notebook](studies/01-case-and-roles/Case_and_roles.ipynb) · no model results |
| 02 · Negation | Does the model use a negative suffix to update its account of an event? | [Handoff](studies/02-negation/HANDOFF.md) | Planned |
| 03 · Shared inference | Can a Turkish premise drive a new inference in English, and vice versa? | [Handoff](studies/03-shared-inference/HANDOFF.md) | Planned · French and symbols follow |
| 04 · Training mixtures | Does apparent English preference survive a change of measurement? What would isolate exposure? | [Handoff](studies/04-training-mixtures/HANDOFF.md) | Planned · observational first |

Give a fresh chat the handoff for one study. Each links back to this branch and includes a first example, predictions and decisions to revisit. Run the notebook locally, show the chat the first outputs and pick the next small test together. Finish each study with a readable executed notebook and a short visual results PDF, including null results.

## What carried over

The numbered directories at the repository root retain the **original** numbering and code. Use the table above for current work.

| Earlier work | What to keep in mind |
| --- | --- |
| [LENS notebook](lens-replication/LENS.ipynb) · [report](lens-replication/REPORT.md) | The notebook model for this work. A better matched random control changed the interpretation of translation correspondence. |
| [Original 2](02-negation-and-morphology/) | Split into case and roles (01) and verbal negation (02). The old pipeline has no model results. |
| [Original 1 pilot](01-cross-lingual-logic/REPORT.md) and [original 3](03-symbolic-reasoning/) | Combined in 03. The logic pilot failed the competence check. Symbolic transfer remains untested. |
| [Original 4](04-training-distribution/) | A starting lexicon and proposed experiments for 04. No training-mixture result yet. |
| [Decision geometry](00-multilingual-refusal/REPORT.md) | Archived. The fictional decisions measure a narrow classification task. |
| [Gaperon](language-heads/REPORT.md) · [Turkish audit](language-heads/competence/RESULTS.md) | Archived. Poor Turkish continuations limit the interpretation of the earlier head effects. |
| [Safety alignment (0B)](00b-multilingual-safety-alignment/REPORT.md) | Separate and paused. The review procedure failed. Safety conclusions remain open. |
