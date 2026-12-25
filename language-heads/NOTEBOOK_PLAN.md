# Which experiment deserves a hands-on notebook?

## Check the Turkish baseline first

The [competence audit](competence/RESULTS.md) changes the priority of this plan. Gaperon kept the same answer across every subject and possessive reversal and passed only one of 30 context pairs in both directions. Start with the [blind review](competence/README.md) and [contrastive notebook](Competence.ipynb). Check each label, then test new verbs and contexts with a fixed grammar and contextual competence gate. Use matched Gaperon and Qwen baselines.

The interaction study below is conditional on a validated behavior. Until then, its outcome describes loss on observed tokens. Do not present it as a mechanism for understanding Turkish.

## Lead with the interaction, then test what it means

**Recommended question.** Why does removing L11H12 barely change predictions on its own, yet substantially worsen Turkish prediction when L11H14 and L9H10 are unavailable?

The strongest starting point is the repeated prediction cost, particularly the block-11 pair. One revealing comparison is the same head removed first and last. The marginal Turkish cost of L11H12 rises from 0.051 to 0.447 nats/token. The joint result replicated on fresh articles. Choosing this pair after examining the subsets makes its ranking exploratory. Freeze it before collecting another sample.

Use the [executed follow-up](Followup.ipynb) to check numbers and [the run guide](RUN.md) to reproduce them. The steps below are a proposed investigation. There is no need to build the full presentation before checking the mechanism.

## 1. Make one prediction transparent

Pick a development article by ID before seeing effects. Print all three full contexts and the actual windows. Decode the first six target tokens in context. Label word starts, word fragments and punctuation. Show the difference in covered text at fixed token count.

Draw a row for each of the six predictions. For the first row the final input is the period. For the second it is the first reference token. Every condition sees exactly the same reference tokens. Show the reference's logit, log probability, rank and five alternatives. A strong Turkish cue can coexist with poor Turkish generation. Review the [original qualitative examples](AUDIT.md) before discussing fluency.

**Plot.** Draw a 3 × 3 heatmap of the same three first tokens scored under each context. Form the own-minus-other log probability difference within each column. Then draw the six losses under clean and edited conditions. Keep the y-axes separate. A drop in the context contrast can come from *higher* probabilities under mismatching contexts.

## 2. Verify the intervention with a small tensor

Use the pinned Gaperon BF16 model and a batch of two triplets. The cloud scripts target CPU. On an 8 GB GPU, put model inputs, cached tensors, masks and intervention indices on the appropriate device. Move stored traces to CPU. Load the SAE only when needed. Check support for BF16 and report changes in precision separately.

1. Find self_attn.o_proj on zero-based blocks 9, 11 and 13. Inspect the input shape. Split the trailing 2,048 coordinates into 32 query heads × 64 values. The eight shared key/value heads are different objects.
2. Concatenate the slices and verify the projection is unchanged. Set one slice to zero. Compute its projected contribution independently using the corresponding columns of the projection matrix. Check that removing it subtracts this contribution up to numerical precision.
3. Match shapes within each comparison. Test a no-op, reinsert the same vector, and swap future tokens while checking earlier predictions. Reproduce [the explicit mask checks](follow_checks.py).
4. Start from full forward passes. Introduce [cached suffix replay](follow_cache.py) only after parity. Cache the post-block-8 residuals and the key/value entries strictly before the first edited position. Editing a head requires recomputing the rest of the block and every downstream state.

## 3. Reproduce the smallest revealing factorial

Call the late-token loss with a set of heads absent $L(S)$. Let A be L11H12 and B be L11H14. Start with clean, A alone, B alone and A+B, each over all six prediction inputs. Then repeat with L9H10 absent. The raw comparison is

$$I_{AB}(S)=L(S\cup\{A,B\})-L(S\cup\{A\})-L(S\cup\{B\})+L(S).$$

Use $S$ empty and then containing L9H10. A positive value means the additional damage exceeds additivity **on the loss scale**. Replicate the same calculation with random head pairs in block 11 and a matched block-9 head. On new articles choose the pair and primary interaction contrast before inference.

**Expected plot.** Put A on the x-axis (available or absent) and draw separate lines for B available and B absent. Parallel lines mean additive effects. Plot one panel per language and a second row with L9H10 removed. Bootstrap article-level second differences. Report paired TR–EN and TR–FR contrasts with a declared multiplicity correction.

Recreate the [16-subset figure](followup/subsets.png) as a check. Average the marginal loss of each head over 24 possible removal orders. The sum of those allocations is algebraically fixed by the joint loss. The contrast between first and last is informative about context dependence.

## 4. Find where non-additivity enters

This is the most useful new experiment. L11H12 and L11H14 read the same block input. They cannot directly use one another's outputs at that site.

- At the block-11 attention output projection, check that the combined difference equals the sum of the two differences. This follows from linearity when their inputs match. A violation beyond rounding suggests a hook or indexing bug.
- At each later residual site, compute the vector second difference of the four conditions. Plot its norm relative to the clean residual norm. Add post-attention, post-MLP and final-normalization checkpoints separately.
- At the output, split NLL into the negative true-token logit and the log partition function. Take the same second difference of each. If the true-token logit effect is additive but NLL is not, competition from alternative tokens may explain the apparent interaction.
- On development data, group high-probability alternatives into audited word continuations, language alternatives and unrelated tokens. Check whether damage concentrates on Turkish suffix fragments. A tokenizer split alone is not a morpheme label.

**Decision.** If the interaction emerges at a particular downstream site, restore that site's clean contribution in the doubly edited run. Use matched sites and equal-norm controls. If the effect appears mainly in the output normalization, focus the notebook on how the measurement scale changes the mechanistic conclusion.

## 5. Separate language cues from ongoing prediction

Use the earlier boundary-only, later-only and interior conditions. Add one-position pulses and draw a matrix with intervention position on one axis and subsequent prediction position on the other. Any influence backwards in time indicates a bug. A diagonal effect would suggest a fresh contribution at each token. A long tail would motivate tracing where the signal persists.

For fresh evaluation, compare whole sentences and token-aligned windows. Hold character span or word count fixed in a sensitivity analysis. Include natural non-period endings and repeated first tokens. Cross difficulty strata with language. Report how many matched examples remain. Compare matched head sets across the whole model before concluding that English and French have more redundant circuits. Small effects in these four heads could mean that other heads do the work.

## 6. Keep the SAE question separate

**Question.** Does the readout identify Turkish consistently across positions, or does it respond to Turkish context at a specific punctuation token?

Reproduce [the activation profile](followup/positions.png). Read the exact block-8 SAE configuration, compute the JumpReLU activations, and reproduce the period scores for all three selected features. At earlier positions, count period and non-period exposures separately. A high AUROC on one fixed token can coexist with near-zero activation elsewhere. Inspect real examples alongside the [short authored probes](follow_examples.py). Avoid labeling the feature from the most favorable examples.

Next run a crossed design. Change the context language, ending punctuation and distance to BOS independently where feasible. Include natural questions, abbreviations, decimals and sentence endings. Test Turkish against other Latin-script languages with overlapping spelling conventions. Use translated sentences and unseen articles. Match token positions and monitor the length changes caused by transliteration.

**Plots.** Use a token-by-token heatmap with readable text, separate frequency from active magnitude, and show paired 16- versus 32-token transitions. Compare AUROC with the fraction of all Turkish positions covered.

For intervention, compute $x' = x-z_j W_{d,j}$ on the original residual. Compare true-token log probability to clean, noise of the same length and active-feature controls. Include reconstruction-only replacement as a diagnostic before interpreting any edit that replaces the full state. The original LENS study and the Gaperon pilot both found poor reconstruction at the readout site.

## 7. Treat the recovery test as a limit on the story

Removing 18837 changes the next Turkish prediction. Restoring the four heads does not reliably recover that change above controls. A plot of vector movement versus recovery makes this concrete. In particular, a large L9H10 vector change does not guarantee large recovery.

Keep one direction of causation per experiment. Block 8 precedes every selected head. Restoring block-11 outputs cannot change what was already measured at block 8. To pursue a downstream path on a separate development split, screen residual and MLP sites for recovery, include no-op and equal-norm controls and freeze the site before testing. Do not select paths on the 64 completed evaluation articles.

## 8. Decide what would change your conclusion

- **Primary notebook direction** — Confirm the block-11 interaction and localize its source. If it disappears when the input unit or loss scale changes, present that dependence explicitly.
- **Second direction** — Test the context and punctuation dependence of the SAE readout. A readout can be reliable within its narrow operating conditions.
- **Defer a mediation claim** until a clean restoration improves the prespecified behavior above controls in an independent sample. Keep the published null result visible.

Reuse the pilot and follow-up to debug code. For new evidence, exclude every URL already used, keep translations together, freeze the article count and checks before inference, and record failure cases. Estimate power from development article differences, including uncertainty in the variance. The same 64 articles cannot confirm the pair selected from their 16-subset table.
