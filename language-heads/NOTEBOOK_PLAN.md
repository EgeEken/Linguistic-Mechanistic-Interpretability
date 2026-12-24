# Build the replication yourself

Start with [Gaperon.ipynb](Gaperon.ipynb) to check the published pilot numbers. For your own notebook, put the inference **between** the data and analysis cells. Reproduce the fixed pilot before designing an independent test. Treat its 64 articles as seen.

## 1. Start with a prediction you can inspect

**Question.** Does changing context language alter the probability of a fixed token? A shared head set could route language cues, carry generally useful predictions, or suppress improbable alternatives. These explanations make different predictions about absolute token probabilities.

1. Load the [pinned checkpoint](RUN.md) and print the model configuration. Expect 16 blocks, 32 query heads, eight KV heads and 64 dimensions per query head. On an 8 GB GPU keep one BF16 model and a single dictionary. Start with two triplets and short sequences. Compute logits only at scored positions. Move saved slices to CPU. The pilot scripts are CPU-specific. In a CUDA notebook place inputs, controls and replacement tensors on the hook device and check BF16 support.
2. Run the six [development prompts](preview.py) before viewing the averages. Hide condition labels when reviewing later interventions. Record language, repetition, grammar and consistency on separate axes. For a translation extension also provide the source and an independent reference to bilingual reviewers. Neither fluent French nor a large first-token effect ensures retained meaning.
3. Rebuild [the sampler](passages.py). Print one complete article pair in three languages, then the actual windows with token IDs. Check that the last context token is 13, joining does not retokenize the prefix, and the next tokens differ. Show first-token strings, bytes per token and the retained fraction of each sentence. Audit truncation, named entities and translated sentence boundaries. Never reshuffle languages separately.

**First plot.** For one article draw the 3×3 matrix of first-token log probabilities. Rows are context languages and columns are fixed targets. Plot the column-wise own-minus-other advantage for each article alongside the six-token loss. Look for cases where the Turkish column has a large context advantage and a low absolute probability. A token can be unlikely everywhere and especially unlikely outside Turkish.

## 2. Establish two baselines

For article i and target t, compute the difference between log probability in the matching context and its average under the other two aligned contexts. Average over articles only after forming the contrast. Check the [frozen gate](PROTOCOL.md). If a language fails, retain its descriptive results and stop causal interpretation for that language.

For local fit, pair consecutive sampled articles and swap six-token references **within** language. Score the same references in both conditions. Use teacher forcing and average all six losses including the first token. Exponentiate the aggregate for PPL. Graph the paired change. This comparison controls for broad language choice but remains sensitive to topic repetition, new sentence openers and lexical overlap. PPL per token depends on segmentation. Avoid ranking intrinsic language competence by raw PPL.

## 3. Reconstruct the head screen in cells

- Cache BOS and the 15 pre-period tokens. Feed the period separately. Start with a full forward pass at the same precision and inspect any cached-versus-full discrepancy. Compare identical-shape runs with and without a cloning hook. A no-op should be exact. Compare every edit with its same-shape baseline.
- Install a forward **pre-hook** on each self_attn.o_proj. Reshape the trailing dimension into 32×64. Plot a single head's vector norms by context language. Verify concatenating the slices reproduces the unmodified projection. Editing a KV head would affect a group of query heads.
- Freeze weights. Enable gradients on the period embedding. Retain the 16 concatenated tensors. For each target, sum its log probabilities on the two other-language rows, then call torch.autograd.grad on the retained tensors. Multiply each gradient by the target mean output minus the recipient activation. Sum over 64 coordinates and average across articles and recipients. This is the first Taylor term of the mean patch. It ignores nonlinear effects and head interactions.
- Show a 16×32 heatmap per target with the same diverging color scale. Reproduce [the screen](results/screen.csv) and top-four Jaccards. Mark the paper's 1B L9H10 **after** ranking. It is an external point of comparison, not a selection constraint.

**Diagnostic for a future run.** On extra development articles compare predicted and exact single-head effects for top, middle and bottom ranks. Plot both against the diagonal. If the screen misses strong exact effects, budget direct patching on development before freezing a new shortlist.

## 4. Separate routing from general disruption

At the period, overwrite the pooled set with target means in each of six ordered directions. Repeat with matched heads and with recipient means on the pooled heads. Check the source and target axes explicitly. A transposed donor index can produce plausible aggregates. See [the slice tests](checks.py).

For each target report three quantities together.

- Absolute recovery in nats, relative to the unchanged recipient. If dividing by the available context gap, divide group means and suppress the ratio when the mean gap is near zero.
- Excess recovery over layer-matched patches. This is the primary contrast. Reproduce [the figure](results/heads.png) and inspect the six directions before averaging.
- Target-minus-source log odds change relative to recipient means. Separate a gain in the target from a fall in the source.

Then zero the same sets from the period through the fifth input token. Plot damage at the first prediction separately from positions 2–6. Compare the effect on the language gap with the effect on ordinary within-language prediction. A gap can shrink through raised alternatives even when the expected token changes little. A future generality test should include a task with weak language demands, matched for baseline loss, and many matched head sets per article.

## 5. Connect sparse features to the intervention

Read the Scope config first. Hook block 8 **after** the residual update, corresponding to hidden_states[9]. Subtract the decoder bias, apply the encoder and learned JumpReLU thresholds, then decode. Compute centered R² within language over the 16 context positions and again just at the period. Show mean active counts and the centered denominator. A negative R² means the sample mean reconstructs better.

Reproduce feature selection by firing-rate contrast on discovery periods. Compare one-vs-rest AUC on evaluation periods. For removal, subtract the active decoder contributions from the original residual. This preserves the reconstruction error. Plot loss of context advantage against equal-norm noise and compare with [the SAE figure](results/sae.png). Report how often the intervention is exactly zero. Do not equate an AUC difference with a causal difference.

**Direction matters.** Every selected head lies downstream of block 8. Removing those heads cannot change an earlier readout. To ask whether the feature feeds the heads, next intervene in this order on fresh data.

1. Save clean block-8 states, each downstream head output and the target log probability.
2. Remove one discovery-selected feature at a time. Compare the downstream change to equal-norm noise and to features matched for firing rate and decoder norm.
3. While keeping the feature edit, restore clean selected-head outputs. Repeat on matched heads. Define rescue as the restored minus edited log probability, averaging before any normalization. Compare selected and matched rescue. Include an identity restore and check whether an effect exists to rescue.
4. A selective rescue supports a pathway under these interventions. Alternative paths, off-distribution edits and compensation remain possible. A null result with a small upstream effect is inconclusive.

## 6. Freeze the next study

For the closest paper comparison, use complete sentences and a fresh article pool with new sources. Contrast single L9H10, single L11H14 and the frozen joint set. Keep a second stratum with shared first tokens for the context and NLL tests. Control position, punctuation, token frequency and script. Estimate uncertainty using article-level differences, keep swapped pairs together and resample head selection in a separate stability analysis. Predefine sample size using development variability and a smallest worthwhile effect.

For a closer LENS extension, compute the language centroid contrast at the same position, layer and checkpoint. Compare equal-norm edits along that direction, random orthogonal directions and SAE decoder directions. Measure downstream head changes and output rescue. A language probe can survive an intervention that alters prediction, and a direction orthogonal to the centroid can still carry language information.

Keep triggered switching outside this notebook unless an authorized harmless fixture is supplied. In a separate fixture study, retain clean natural-language controls and independently evaluate source meaning, target language and generation quality. Do not infer a trigger mechanism from this pilot.
