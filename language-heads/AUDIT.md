# Development review

Six original benign sentence stems, batched greedy decoding, 24 new tokens maximum. The stimuli and settings are in [preview.py](preview.py). I reviewed the completions before inspecting the aggregate development scores. Below are qualitative judgments from one review. There is no reference translation in this exercise.

| Scenario | Output language | Fluency and repetition | Relation to prompt |
|---|---|---|---|
| Train, EN | English | Grammatical start, repeats excitement about seeing the train | Mentions the train, odd from arriving passengers |
| Train, FR | French | Coherent through the cutoff | Station employee welcomes the travelers |
| Train, TR | Turkish fragments | Repeats “ulaştıktan sonra” | No complete event follows the arrival |
| Garden, EN | English | Repeats a sentence frame | Watering the plants fits dry soil |
| Garden, FR | French | Coherent start | Gardener looks around the garden, no resolution yet |
| Garden, TR | Turkish fragments | Malformed quantity and abrupt restart | A rainfall claim conflicts with the dry spell |

These examples do not estimate a language success rate. There is no assumption of competent Turkish generation. A base model can prefer a Turkish continuation over an English one at a boundary without maintaining a plausible story.

## Feasibility sample

The first 12 eligible dev articles have zero-based sentence start indices 645, 428, 396, 786, 857, 711, 462, 607, 766, 311, 118 and 373. Inspection of the first two triples found a learning discussion and a geographical description. The former illustrates why article alignment need not guarantee clause-level equivalence. The 16-token cutoff can start inside a word.

| Development measurement | EN | FR | TR |
|---|---:|---:|---:|
| Six-token NLL, nats/token | 3.560 | 2.843 | 4.344 |
| Context-window R² | .632 | .639 | .496 |
| Period R² | .081 | .003 | −.463 |

The development script also prints a within-context comparison of three different target tokens and a cyclic distractor check. Both are sensitive to token frequency. The frozen evaluation compares the **same token** across different contexts and pairs articles symmetrically for the six-token swap. No free-response quality threshold was tuned on the holdout.
