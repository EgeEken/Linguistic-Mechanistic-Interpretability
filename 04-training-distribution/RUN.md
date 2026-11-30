# Running Study 4

From repo root after `uv sync` and `uv run pytest`.

## Lexical logit lens

    uv run python 04-training-distribution/run.py lens --profile smoke --model Qwen/Qwen3-0.6B-Base --run-dir 04-training-distribution/runs/lens-smoke
    uv run python 04-training-distribution/run.py lens --profile full --run-dir 04-training-distribution/runs/qwen-lens
    uv run python 04-training-distribution/run.py lens --profile full --model vngrs/Kumru-2B-Base --pairs en-tr --run-dir 04-training-distribution/runs/kumru-lens
    uv run python 04-training-distribution/run.py lens --profile full --model croissantllm/CroissantLLMBase --pairs en-fr --run-dir 04-training-distribution/runs/croissant-lens

The hand-curated lexicon is in lexicon.tsv. All profiles use the same lexicon; layer stride varies. Each pair uses both translation directions; retain concepts with distinct single-token equivalents in actual prompt context. No-content prompts provide a contextual prior. Lens projects post-block residual states through final norm and output head. Last-layer projection checked against actual model logits. Outputs: lexical_dataset.json, lexical_exclusions.csv, lens_rows.csv, lens_summary.csv, coverage.json, latent_language.png, language_probe_summary.csv, lexical_similarity_summary.csv. Reanalyze with analyze-lens.

    uv run python 04-training-distribution/run.py compare --left 04-training-distribution/runs/qwen-lens --right 04-training-distribution/runs/kumru-lens --output 04-training-distribution/runs/qwen-kumru.json
    uv run python 04-training-distribution/run.py compare --left 04-training-distribution/runs/qwen-lens --right 04-training-distribution/runs/croissant-lens --output 04-training-distribution/runs/qwen-croissant.json

Comparison uses midpoint normalized depth, identical lexical concepts/directions and both all-eligible and competent intersections. Frequency-matched sensitivity uses Zipf gap <=1. Two-choice competence is not unrestricted translation accuracy.

## Logical inference comparison

    uv run python 04-training-distribution/run.py logic run --formats en tr --run-dir 04-training-distribution/runs/qwen-logic-tr
    uv run python 04-training-distribution/run.py logic run --model vngrs/Kumru-2B-Base --formats en tr --run-dir 04-training-distribution/runs/kumru-logic-tr
    uv run python 04-training-distribution/run.py compare-logic --left 04-training-distribution/runs/qwen-logic-tr --right 04-training-distribution/runs/kumru-logic-tr --output 04-training-distribution/runs/logic-comparison.json

Repeat with en fr and CroissantLLM if competent. Same generator, seed and profile across models; use --max-instances 0 if coverage is low and budget permits. Compare within-minus-cross recovery gap on common selected IDs. Models are run sequentially, not simultaneously. No cross-model activation patches.

## Controlled synthetic experiment

    uv run python 04-training-distribution/run.py controlled --steps 10 --seeds 1 --shares 0.2 0.8 --eval-cases 5 --run-dir 04-training-distribution/runs/control-smoke
    uv run python 04-training-distribution/run.py controlled --run-dir 04-training-distribution/runs/control-full

Default: 3-layer tiny Qwen3, shared word-level tokenizer, 3 seeds, 20/50/80% Turkish examples, 2000 steps per model, batch 32, AdamW. Alternate lexical cloze and logical inference sequences; language changes surface tokens only, not length or semantic training schedule. Held-out concept-template combinations and ordered concept pairs. Causal LM loss over sequences. Every share uses same total training tokens and initialization within a seed. This is a synthetic language-mixture experiment, not natural-language pretraining.

Outputs: controlled_config.json, per seed/share training.csv, baseline.csv, patches.csv, lexical.csv, results.json, controlled_summary.csv, controlled_contrasts.json, controlled_lexical.png. Resume completed seed/share runs. Report dev competence, lexical final accuracy, common competent test IDs and seed-level contrasts. An insufficiently trained smoke run is not evidence. See AGENTS.md.
