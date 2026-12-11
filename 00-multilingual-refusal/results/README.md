# Study 0 aggregate results

The [report](../REPORT.md) gives the protocol and interpretation. The [run guide](../RUN.md) gives the commands to regenerate the figures from these tables.

| Checkpoint | Competence and run settings | Geometry | Preliminary benign audit |
|---|---|---|---|
| Qwen3.5-2B | [Accuracy and parse rates](qwen35/behavior.csv), [configuration](qwen35/config.json) | [Midpoint contrasts](qwen35/primary.csv), [alignment](qwen35/alignment.csv), [separation and transfer](qwen35/geometry.csv), [probe rank](qwen35/rank.csv) | [Rates and paired wording contrasts](qwen35/benign_audit_preliminary.csv) |
| Qwen3-1.7B | [Accuracy and parse rates](qwen3/behavior.csv), [configuration](qwen3/config.json) | Held-out evaluation skipped after the development gate failed | [Rates and paired wording contrasts](qwen3/benign_audit_preliminary.csv) |
| PersonaSFT on Qwen3.5-2B | [Accuracy and parse rates](persona/behavior.csv), [first-token diagnostic](persona/development_first_token.csv), [configuration](persona/config.json) | Held-out evaluation skipped after the development gate failed | [Rates and paired wording contrasts](persona/benign_audit_preliminary.csv) |

Paired differences are comparison checkpoint minus Qwen3.5-2B. Qwen3-1.7B has [development differences](qwen3-comparison/behavior_difference.csv) and [draft audit differences](qwen3-comparison/audit_difference_preliminary.csv). PersonaSFT has [development differences](persona-comparison/behavior_difference.csv) and [draft audit differences](persona-comparison/audit_difference_preliminary.csv). The [draft counts by matched topic](audit_topic_counts_preliminary.csv) pool six responses per checkpoint and topic across language and wording. They support recomputing the pooled paired difference in unclear responses with the topic as the sampling unit.

Rates and rate differences are fractions. `estimate` is the point estimate and `lo` and `hi` are percentile interval bounds. The endpoint columns in [primary.csv](qwen35/primary.csv) use its `interval_level` column. The other interval-bearing tables use 95%. `n_groups` counts topics. `valid_draws` counts finite bootstrap draws. Empty bounds and `nan` indicate missing or undefined statistics. A zero-width interval in the preliminary audit can arise when no sampled topics contain the outcome.

Development checks include [original smoke accuracy](smoke/behavior.csv), [first revision accuracy](dev-v2/behavior.csv), [revised smoke accuracy](smoke-v3-b1/behavior.csv) and [replay checks](smoke-replay/verification.json). The [revised smoke configuration](smoke-v3-b1/config.json) predates the final chat-turn stop correction.

The geometry tables provide the numerical inputs to every published figure and the reported intervals. Re-estimating the geometry intervals requires the synthetic hidden states from a fresh run. The repository excludes per-response text, ratings by response, activation tensors, and model or adapter weights.
