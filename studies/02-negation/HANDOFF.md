# 02 · Does verbal negation change the event the model uses?

Help me work through [this study](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research/studies/02-negation) on the [research branch](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research). I run Jupyter locally on an RTX 3070 Ti laptop with 8 GB VRAM and 32 GB RAM. Guide me one small experiment at a time, as in [LENS](../../lens-replication/LENS.ipynb). Check the current files, [repo instructions](../../AGENTS.md) and [illustrated plan](../Turkish_LLM_Research_Plan.pdf) first. My local outputs may be ahead of GitHub. Start from the last result I share, or the first step below if we are starting fresh.

## First session

The [earlier proposal](../../02-negation-and-morphology/README.md) contains an unvalidated pipeline. Start a small notebook. Borrow the local setup and scoring idea from [01](../01-case-and-roles/Case_and_roles.ipynb) if they worked. Check negation competence independently.

Try *Ali geldi.* and *Ali gelmedi.* Ask *Ali geldi mi?* in separate runs. Then test something the negative suffix actually changes. Here is a development example.

> Başlangıçta kapı kapalıydı. Kapının durumunu değiştirebilecek tek kişi Ali’ydi.<br>
> Ali kapıyı açtı. / Ali kapıyı açmadı.<br>
> Başka hiçbir şey olmadı. Sonunda kapı açık mıydı?

Expect **evet** for *açtı* and **hayır** for *açmadı*. Ask *Sonunda kapı kapalı mıydı?* and both answers reverse. Let me check the Turkish and inspect the raw generations. Keep the two event versions in separate prompts.

## Hypotheses and milestones

1. **Detection and use can diverge.** Compare direct action questions with final-state questions on the same events. Reverse the starting state and action together, e.g. open → close. Cross action polarity with the queried state. A fixed “negative suffix means hayır” strategy must fail half of the balanced state questions. Show a small error table split by question and polarity.
2. **A state at the verb may carry polarity forward.** If the model handles the contrasts, exchange affirmative and negative verb-final states before the question. For the example above, a negative donor should reduce the log odds of *evet* for *açık* and increase them for *kapalı*. Check identity, matched affirmative paraphrases and a meaning-preserving edit. Compare the verb and sentence boundary on development if segmentation obscures the result.
3. **Does form matter?** Annotate the suffix by hand and display real token boundaries. Test another verb family and tense. Compare *değil* only in appropriate constructions. *Ali evde değil* changes the predicate type relative to *Ali gelmedi*. A difference in that pair cannot isolate suffixation.

Before claiming transfer, choose a competence threshold separately for direct and state questions, freeze the prompt, position and analysis, and reserve fresh verb and template families. Keep all variants together. Plot paired changes with uncertainty across event families.

## Useful detours

If direct polarity works and the state fails, test a shorter context or an explicit initial-state reminder. If the effect follows token count, look for a matched inflection before attributing it to the tokenizer. If Turkish works reliably, compare equivalent English and French events in the same model. Keep scope and double negation for a specific follow-up.

[Zhou et al.](https://proceedings.mlr.press/v306/zhou26bq.html) motivate separating polarity information from its later use. [Başar & Bisazza](https://aclanthology.org/2026.sigturk-1.9/) motivate inspecting suffix and token boundaries.

## Working together

Explain the prediction before giving me the next short cell. Let me run it. Follow surprises if a small check could distinguish two explanations. Tell me what would change your mind. Log changes on development data and reserve fresh examples for confirmation. If the task fails, show the errors and diagnose the failure. Keep the notebook readable. Finish with measured evidence, limits and a short visual results PDF, even for a null result. Keep any published work on `research`.
