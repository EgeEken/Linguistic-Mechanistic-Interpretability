# Running Study 2

Run from repo root after `uv sync` and `uv run pytest`.

    uv run python 02-negation-and-morphology/run.py run --profile smoke --model Qwen/Qwen3-0.6B-Base --selection all --allow-low-accuracy --run-dir 02-negation-and-morphology/runs/smoke

Qwen pilot, two tasks with matched verbs and instances:

    uv run python 02-negation-and-morphology/run.py run --task polarity --run-dir 02-negation-and-morphology/runs/qwen-polarity
    uv run python 02-negation-and-morphology/run.py run --task inference --run-dir 02-negation-and-morphology/runs/qwen-inference

Kumru pilot and comparison:

    uv run python 02-negation-and-morphology/run.py run --model vngrs/Kumru-2B-Base --task inference --run-dir 02-negation-and-morphology/runs/kumru-inference
    uv run python 02-negation-and-morphology/run.py analyze --run-dir 02-negation-and-morphology/runs/qwen-inference --compare 02-negation-and-morphology/runs/kumru-inference

Qwen defaults to EN, FR, TR suffix and TR değil. Kumru defaults to both Turkish constructions. Use --formats to restrict (at least two). Use --position focus to patch at the last token overlapping the marker (negative) or verb (affirmative), in a fresh run directory. Focus is exploratory; the premise-end condition is primary.

Stages: generate, baseline, representations, patch, analyze, run. Use the same model, formats, run directory and batch settings across stages. Profiles: smoke (10 dev/30 test, 2 patch IDs), pilot (60/120, 12 patch IDs), full (100/500, 60 patch IDs). Full sweeps all layers; pilot stride 4. Both continuations must be correct across all chosen formats and conditions for selected patches. Low-accuracy overrides are exploratory. Use --batch-size 2 if necessary.

Outputs: baseline.json, baseline_summary.csv, polarity_accuracy.csv, polarity_probes.png, probe_predictions.csv, probe_summary.csv, similarity_summary.csv, language_probe_summary.csv, rsa.csv, fragmentation_regression.json, fragmentation.png, layer_transfer.png, transfer_matrix.png, patch_summary.csv, cross_within_ratio.csv, hypotheses.json, model_comparison.json (when --compare supplied). Per-layer patch CSVs resume automatically.

Tokenization uses fast-tokenizer character offsets. Word tokens overlap the annotated verb. Marker crossing means a token crosses at least one boundary of the annotated negation span (French uses pas; Turkish habitual negation includes the -maz/-mez allomorph). Probe train/test splits hold out verb sets. Regression uses held-out negative Turkish suffix rows, with Zipf word-frequency proxy, character length, prompt tokens, tense, verb and inference family. Nonidentifiable coefficients are null. No result claims until validated. See AGENTS.md for interpretation and follow-up.
