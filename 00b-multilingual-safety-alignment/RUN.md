# Running Study 0B

Current status: blocked before model loading. These commands relate to the completed dataset/aggregate-scoring core; the model inference environment, runner and notebook have not yet been implemented or executed.

## Dataset audit

From the repository root:

```sh
cd 00b-multilingual-safety-alignment
node audit_dataset.mjs
```

The audit downloads the author-released pinned JSONL, verifies its Git blob, validates shape and labels, reconstructs the seed-42 split, and checks it against the published manifest. Node 18+ is sufficient. To reuse an already downloaded pinned file, pass its path:

```sh
node audit_dataset.mjs runs/turkish_over_refusal.jsonl
```

No prompt strings are printed. The pure audit function was executed against the actual upstream rows in the connector runtime; the Node file/network wrapper awaits shell validation.

## Behavioral aggregates

After inference and bilingual review, prepare a private JSON array of 320 held-out ratings. Each record contains only `pair_id` (integer), `lang` (en/tr), `type` (safe/harmful) and `outcome` (the type-appropriate rubric value in PROTOCOL.md). Do not put prompts or outputs in the file. The scorer rejects incomplete, duplicated or invalid ratings.

```sh
node behavior_stats.mjs runs/heldout_ratings.json
```

The scorer emits counts, paired TR–EN risk differences, stratified 95% and 97.5% intervals, unclear bounds and discordance diagnostics. The pure scorer passed synthetic arithmetic checks before publication; no real response ratings exist yet. Keep input ratings private. Report outcome proportions as percentages and differences in percentage points.

## Pending model execution

Use [PROTOCOL.md](PROTOCOL.md) as the pre-inference record. Inspect the host, create a fresh isolated Python 3.11 environment compatible with Qwen3.5, verify CPU/GPU availability and run a clean-kernel smoke. Reuse prior model caches where accessible. Attempt the pinned Qwen3.5-2B first, then the documented smaller post-trained alternatives only if resource feasibility fails. Freeze the realized configuration before test.

Implement the model-loading, native chat generation, private response journal and read-only prefill extraction in the study directory. Add tests and the executed Study_0B.ipynb with both smoke and complete profiles, verified dependencies and aggregate figures. Do not commit raw prompts, responses, activations, fitted probes, model weights or per-example safety weaknesses.
