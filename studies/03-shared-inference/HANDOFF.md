# 03 · Can a Turkish premise drive an inference in English?

Help me work through [this study](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research/studies/03-shared-inference) on the [research branch](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research). I run Jupyter locally on an RTX 3070 Ti laptop with 8 GB VRAM and 32 GB RAM. Guide me one small experiment at a time, as in [LENS](../../lens-replication/LENS.ipynb). Check the current files, [repo instructions](../../AGENTS.md) and [illustrated plan](../Turkish_LLM_Research_Plan.pdf) first. My local outputs may be ahead of GitHub. Start from the last result I share, or the first step below if we are starting fresh.

## First session

Start from [01](../01-case-and-roles/HANDOFF.md) if it has a reliable event and swap. Inspect the latest evidence. The [old three-way logic pilot](../../01-cross-lingual-logic/REPORT.md) failed its 60% development threshold in all three languages, with 0/30 eligible held-out continuations. Its 216 smoke interventions used one logical instance. The [symbols study](../../03-symbolic-reasoning/README.md) has no model results. Their code is optional.

Build one worked example in a notebook. First check the whole task in Turkish alone and English alone. Generate the correct labels by hand or a truth table. Show the unedited answers.

| Event | Rule given later | Doctor’s badge |
| --- | --- | --- |
| The doctor pushed the pilot. | Pusher blue, other yellow | blue |
| The pilot pushed the doctor. | Pusher blue, other yellow | yellow |
| The doctor pushed the pilot. | Pusher yellow, other blue | yellow |
| The pilot pushed the doctor. | Pusher yellow, other blue | blue |

Use natural sentences for the rules. Ask about the pilot too. Reverse clause order independently of color assignment. The question and rule come **after** the event position we patch.

## What should transfer?

- **Within a language.** For a fixed recipient prompt, alternate the donor between the two events. Switching to doctor-as-pusher should move the doctor’s answer toward blue under the first rule and toward yellow under the second. Validate identity, same-event paraphrases and an unrelated event with the same eventual answer. Compare full label log probabilities. An unconditional preference for blue cannot explain a reversal.
- **Between languages.** In that same checkpoint, try Turkish donors *Doktor pilotu itti.* and *Doktoru pilot itti.* in a fixed English recipient. Then exchange English donors into Turkish. Use a comparable end-of-event position before the rule. Confirm that each recipient still answers in the expected language. Compare each direction to its own within-language effect.
- **Beyond familiar words.** If both directions work, repeat with new verbs or alternate names. Consider French next. A later symbolic test could use `push(D,P)` and a legend with shuffled aliases. Check notation competence independently, vary the legend language and test both directions. Symbolic strings may still rely on language-specific scaffolding.

Choose minimum competence for both rules and a positive within-language effect on development. Freeze one site and a fresh event split. Keep translations, rule reversals, questions and symbolic variants together. Plot paired signed effects per direction with intervals over independent events. Report coverage and raw changes even if the within-language denominator is tiny.

## How to interpret a surprise

If one direction fails, check token alignment, recipient competence, wording and lexical overlap. If both succeed, the state carries usable information across these tasks. The experiment cannot establish identical circuits or an internal formal language. A clean failure of within-language transfer is a useful reason to revisit the event representation.

[Dumas et al.](https://aclanthology.org/2025.acl-long.1536/) provide a cross-language patching precedent. Here the later rule determines how to use the transferred event.

## Working together

Explain the prediction before giving me the next short cell. Let me run it. Follow surprises if a small check could distinguish two explanations. Tell me what would change your mind. Log changes on development data and reserve fresh examples for confirmation. If the task fails, show the errors and diagnose the failure. Keep the notebook readable. Finish with measured evidence, limits and a short visual results PDF, even for a null result. Keep any published work on `research`.
