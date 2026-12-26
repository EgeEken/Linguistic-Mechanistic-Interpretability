# 01 · Does the model know who pushed whom?

Help me work through [this study](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research/studies/01-case-and-roles) on the [research branch](https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability/tree/research). I run Jupyter locally on an RTX 3070 Ti laptop with 8 GB VRAM and 32 GB RAM. Guide me one small experiment at a time, as in [LENS](../../lens-replication/LENS.ipynb). Check the current files, [repo instructions](../../AGENTS.md) and [illustrated plan](../Turkish_LLM_Research_Plan.pdf) first. My local outputs may be ahead of GitHub. Start from the last result I share, or the first step below if we are starting fresh.

## First session

Open [Case_and_roles.ipynb](Case_and_roles.ipynb) and [RUN.md](RUN.md). This starts as one unrun example set. Inspect the Turkish sentences with me, then help me run through **the eight raw answers**. Look at those before interpreting the log probabilities. I want to understand the computation myself. Start with one error or one pair of contrasting answers.

The [previous audit](../../language-heads/competence/RESULTS.md) found that Qwen3-1.7B-Base got both directions right on 10/10 case government pairs and 3/10 role pairs. Those small, different tasks motivate the question. The new checkpoint is **post-trained Qwen3.5-2B**. Its competence here is unknown.

## What would we learn?

1. **Behavior.** In *Doktor pilotu itti* the doctor acts. In *Doktoru pilot itti* the pilot acts. Case should beat noun position. Reordering the same event should preserve both answers. Score `İten kimdi?` and `İtilen kimdi?` separately against the same bare nouns. Inspect generation, token splits and formatting independently. Picking the first noun as actor gets every object-first sentence wrong.
2. **Causal use.** Does a state at the last verb token already influence both answers in opposite directions, before the question is visible? A noun preference could shift both answers together. A suffix heuristic could still pass this test.
3. **Reasoning.** Can the same event survive a change of voice and drive an answer determined by a rule supplied later? That is the most interesting step if the earlier ones work.

## Milestones and decisions

- **From one set to a pilot.** Ask me to check naturalness and plausible actors. Choose several reversible verbs. Adapt both questions to each verb. Balance suffix variants, noun order and answer frequency. Compare the summed log probabilities of the complete noun continuations. Count ties as failures. A sentence passes only if both correct nouns win. Plot both-role accuracy by order and by verb. Keep the four forms of an event together.
- **Decide whether to patch.** The proposed 24 development sets give 192 questions. Require at least 39/48 sentences in **each** order. If weak, check the question forms, bare noun bias and segmentation. Try a new development version or a more capable checkpoint if warranted. We propose 80% as a practical cutoff specific to this task.
- **Try one swap on development.** Fix the target *Pilotu doktor itti.* Copy the residual after one block at the last token of *itti* from either donor above. Preserve the target suffixes, question and all other states at that layer. Check actual token offsets, prefix equality across questions, and no-hook versus identity scores. Verify the residual hook on the Qwen3.5 text blocks.
- **Predict a direction.** Define `D = log P(doktor) − log P(pilot)` for each question. Switching the donor from doctor-as-actor to pilot-as-actor should lower D for the pusher and raise D for the person pushed. Compare with swapping donors that only reorder the same event. Repeat with the noun sequence reversed, rotating fixed targets. If the effect follows position, check token alignment before claiming role transfer.
- **Confirm once.** Freeze checkpoint, prompts, metrics, layer, control contrasts and cutoffs before 48 fresh sets with unseen verbs and noun pairs. Require 77/96 passing sentences per order. Otherwise report behavior alone. Report signed shifts and flips, with paired 95% intervals resampling complete sets. Check both predicted directions against reordering in both noun orders. A null at one site leaves other sites open.

## Where to go if it works

Try *Pilot doktor tarafından itildi.* The subject changes, the pusher stays the same. Or reveal a badge rule after the swap. Switch the colors assigned to the two roles and ask about each person. A genuine use of the event should reverse the color effect when the rule reverses. Vary clause order. This can lead to [03](../03-shared-inference/HANDOFF.md). Choose whichever test best challenges the current explanation.

[Turkish reversible events](https://doi.org/10.3389/fnhum.2026.1968429) inform the contrasts. [Keleş & Deniz](https://aclanthology.org/2025.cmcl-1.26/) motivate direct role questions. [Zhang & Nanda](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html) inform the patch controls. This is a new text experiment.

## Working together

Explain the prediction before giving me the next short cell. Let me run it. Follow surprises if a small check could distinguish two explanations. Tell me what would change your mind. Log changes on development data and reserve fresh examples for confirmation. If the task fails, show the errors and diagnose the failure. Keep the notebook readable. Finish with measured evidence, limits and a short visual results PDF, even for a null result. Keep any published work on `research`.
