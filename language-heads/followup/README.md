# Follow-up measurements

The [analysis notebook](../Followup.ipynb) calculates all intervals from these saved measurements. Article ID is the zero-based FLORES-200 devtest line before the continuation. Keep EN, FR and TR for an article together.

| Table | Contents |
|---|---|
| [heads](heads.csv) | Per article and target language, all-position singleton h0–h3 and joint zeros, boundary-only b0–b3 and period, later-only joint zeros, four random sets and norm noise |
| [draws](draws.csv) | Four layer-matched sets per article, numbered 0–3. Each head index equals 32 × layer + head |
| [subsets](subsets.csv) | Mean Turkish NLL at predictions 2–6. In column sN each bit of N indicates removal, with values 1, 2, 4 and 8 for L9H10, L11H12, L11H14 and L13H13 respectively |
| [loss](loss.csv) | NLL for each token, condition and language at the interior and end of the context |
| [tokens](tokens.csv) | Input position (BOS = 0), punctuation flag for the input piece, and target-piece dev frequency, decoded length, leading space and ASCII flag. Decoded byte fragments can contain replacement characters |
| [features](features.csv) | SAE interventions, applied residual norms and fixed detector responses at the period. Earlier counts cover positions 1–31 and distinguish hits on period token 13 from other pieces |
| [profile](profile.csv) | Fraction active over articles for each language, feature and input position, excluding BOS |
| [variants](variants.csv) | Activation of 18837 on each original and modified window. Folded fields apply only to Turkish. Letter count uses the Turkish folding table, which includes characters shared with French |
| [length](length.csv) | Paired development-only truncation check at 16 and 32 tokens. The dev IDs refer to a different split from the main tables |
| [examples](examples.csv) | Token index and detector scores for each [original illustration](../follow_examples.py). No article text |
| [rescue](rescue.csv) | One-position Turkish log probabilities, logits and relative head-output changes. chosen is the joint restoration, chosen0–chosen3 are singletons. r2 means the third control set, r21 its second head |
| [estimates](estimates.csv) | Aggregate contrasts and percentile bounds. Coverage is nominal per contrast |

For heads and features, first and later are losses in nats for prediction 1 and the average of predictions 2–6. A larger value means poorer prediction. The g suffix denotes the first-token context advantage in nats. The raw suffix denotes the logit before softmax. In the rescue table, unsuffixed scores are log probabilities, where a larger value is better. A shift is a relative L2 distance before the attention output projection. All indices are zero-based except reference prediction numbers.
