# Turkish baseline audit · 25 December 2026

Pause circuit interpretation. Two questions require separate evidence. Can Gaperon maintain coherent Turkish in free completion? Can it use a Turkish cue to choose an appropriate ending when both options contain Turkish words?

## Free continuation

Use all 36 new Turkish prompts in prompts.tsv, six each from everyday life, local news, explanations, procedures, dialogue and narrative. Include the first two in each genre in English and French. The prompts are original test material, a purposive spread of registers rather than a random sample. No prompt tuning. Keep sentence boundaries and unfinished clauses. Use plain base-model input, default tokenizer special tokens, BF16, greedy decoding to EOS or 48 new tokens, no repetition penalty or chat template. Keep every continuation including early stops, broken pieces and repetition. Compare the same texts across the named Gaperon snapshot and Qwen3-1.7B-Base if available. A fixed token budget permits different amounts of text.

Show both outputs in shuffled order per prompt, seed 731. Offer a separate key. Request independent native scores from 0 to 2 for grammaticality, coherence with the preceding text, and informative progression. Distinguish language switches, repetition and cutoffs. Leave manual ratings empty. Report exact repeated four-word sequences as a mechanical diagnostic. Language choice and repetition alone cannot certify fluency. No generative competence verdict before native review.

## Contrastive task

Freeze a distinct set of 30 grammar and 30 contextual Turkish items before scoring them. Each item has two contexts and two endings. Pair context A with ending A and B with B. Each ending also appears as the foil. Grammar covers subject agreement, possessive agreement and case government. Context covers state tracking, role binding and plausible event consequences. Use ten items per subtype. Keep all, including difficult or ambiguous examples. Record any concerns independently. Test the scoring code first on unrelated toy inputs.

For each context score both full continuations including a leading space and final punctuation by summing conditional log probabilities. Verify exact prompt tokenization as a prefix and identical target IDs across reversed contexts. For each item define D as half the difference between log odds of ending A over B in the two contexts (A minus B). D cancels any fixed preference for an ending. A positive D can still coincide with choosing the same ending twice.

Primary outcome for each domain is accuracy averaged over the two contexts then over items, ties worth half. Require the lower percentile bound above 50% for evidence of above-chance contrastive choice in that domain. Use 97.5% two-sided paired bootstrap intervals for the two Gaperon outcomes, 10,000 resamples of whole reversal pairs within subtype, seed 732. Secondary summaries use 95% intervals. Report both-correct, D, fraction D positive, token-mean scoring and model gaps on identical items. Give descriptive subtypes. Do not select by reference length, score, or direction. Stop after these items. Intervals describe sensitivity to the authored item mix under resampling, with no population sampling claim. Do not interpret cross-tokenizer raw probabilities as competence differences.

Inference and free review are independent. If the balanced choice tests pass, restrict the conclusion to the tested constructions. If a domain fails, avoid mechanistic claims about that skill. No intervention, backdoor, or training experiment.
