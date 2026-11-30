# Running Study 3

From repo root after `uv sync` and `uv run pytest`:

    uv run python 03-symbolic-reasoning/run.py run --profile smoke --model Qwen/Qwen3-0.6B-Base --selection all --allow-low-accuracy --run-dir 03-symbolic-reasoning/runs/smoke
    uv run python 03-symbolic-reasoning/run.py run --profile pilot --run-dir 03-symbolic-reasoning/runs/pilot

Reuse the exact Study 1 dataset:

    uv run python 03-symbolic-reasoning/run.py run --source-data 01-cross-lingual-logic/runs/full/dataset.json --profile full --run-dir 03-symbolic-reasoning/runs/full

Stages: generate, baseline, representations, patch, analyze, run. Natural-language prompts remain identical to Study 1. Symbolic formats: ASCII (!, =>) and Unicode (¬, →), with English legends and demonstrations. All five formats share logical IDs and answer labels. Use --formats en fr tr ascii to reduce sweep size, or --formats en tr unicode for diagnostics. Keep the same format subset and settings across stages. Use --batch-size 2 or 4 for low memory. Each selected logical ID has two continuations, five formats, two conditions; 25 ordered pairs x 4 controls per continuation per layer. Full sweeps can be expensive.

Outputs: dataset.json, baseline_summary.csv, probe_predictions.csv and probe_summary.csv (held-out polarity), similarity_pairs.csv and similarity_summary.csv (matched vs same-outcome/answer/family/polarity unrelated controls, nearest prefix length), rsa.csv (correlation of within-format cosine geometry on up to 256 matched prefixes), cross_format_probes.png, cross_format_similarity.png, layer_transfer.png, transfer_matrix.png, patch_summary.csv and hypotheses.json. Per-layer patches resume automatically.

H1 is midpoint matched-minus-control cosine, H2 midpoint bidirectional polarity-probe transfer, H3 paired-continuation advantage over unrelated patches. Inspect all layers and controls for context, not post-hoc hypothesis selection. See AGENTS.md for decision rules.
