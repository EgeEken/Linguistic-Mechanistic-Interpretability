# Running Study 1

Run commands from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use a current NVIDIA driver (CUDA 12.8 wheels on Windows/Linux). No system CUDA toolkit is required for the PyTorch wheels.

    uv sync
    uv run pytest

Run a small real-model integration test first. It intentionally bypasses the competence gate; do not interpret these results as research evidence.

    uv run --directory 01-cross-lingual-logic python -m logic_study run --profile smoke --run-dir runs/smoke --model Qwen/Qwen3-0.6B-Base --selection all --allow-low-accuracy

The main pilot uses Qwen3-1.7B-Base. It first evaluates all prompts, then patches up to 12 held-out logical instances across all language pairs, if both clean and corrupted prompts are answered correctly in all three languages. Development accuracy must reach 60% in each language.

    uv run --directory 01-cross-lingual-logic python -m logic_study run --profile pilot --run-dir runs/pilot

To run stages separately (recommended before a long sweep):

    uv run --directory 01-cross-lingual-logic python -m logic_study generate --profile full --run-dir runs/full
    uv run --directory 01-cross-lingual-logic python -m logic_study baseline --profile full --run-dir runs/full
    uv run --directory 01-cross-lingual-logic python -m logic_study analyze --run-dir runs/full
    uv run --directory 01-cross-lingual-logic python -m logic_study patch --profile full --run-dir runs/full
    uv run --directory 01-cross-lingual-logic python -m logic_study analyze --run-dir runs/full

Profiles:

| Profile | Dev instances | Test instances | Max patched instances | Layer stride |
|---|---:|---:|---:|---:|
| smoke | 10 | 30 | 2 | 14 |
| pilot | 60 | 120 | 12 | 4 |
| full | 100 | 500 | 60 | 1 |

Each instance has 2 continuations, 3 languages and 2 premise conditions (12 baseline prompts). Patch runs use 9 ordered language pairs and 4 intervention types per eligible continuation per layer. The full run can therefore take considerably longer than the baseline. Mid-layer and final-layer checks are always included. Use --max-instances 0 to remove the cap. Start with batch size 8; use --batch-size 2 or 4 if VRAM is insufficient. Use the same batch size, device, model and dtype for baseline and patch. Use separate run directories for changed settings.

The dataset is generated offline. The first model run downloads model weights and tokenizer from Hugging Face. Auto device uses CUDA, MPS or CPU. CPU works but is slow. Model revisions and versions are saved in the run metadata; use --revision with a commit SHA to reproduce exactly. On subsequent runs, completed patch layers are skipped. A failed layer starts over, not the entire sweep. The dataset and baseline are also reused. Use a fresh run directory to change model, seed, dataset, or patch configuration.

## Output files

- dataset.json: seed, canonical logical forms and split.
- baseline.json: all prompt outcomes, logits, lengths and model metadata.
- baseline_summary.csv / baseline.png: accuracy by language, family, condition and outcome.
- patch_config.json: selection, layer indices, competence gate and controls.
- patches/layer_XX.csv: one row per intervention. Zero-based layer indices refer to residual stream after each decoder block.
- patch_summary.csv: grouped logit effects, aggregate recovery, patched accuracy and clustered bootstrap CIs.
- layer_transfer.png: 3 × 3 grid of layer sweeps, including all controls.
- transfer_matrix.png: mid-layer transfer matrix.
- hypotheses.json: predefined H1–H3 descriptive contrasts and confidence intervals; records incomplete or exploratory runs.

## Interpretation

Baseline predicts among single-token A/B/C labels, not unrestricted generation. Every prompt has three demonstrations and randomized answer mapping. The two continuations have the same premise prefix but opposite queries. Donor activations are computed on the prefix alone. Before patching, the runner checks prefix-only/full-run state agreement, identity patch parity and a final-layer null intervention.

Transfer inserts a clean premise state. Same-premise control inserts a corrupted premise state from the source language. Unrelated control inserts a different instance's clean state matched on semantic outcome and answer label. Random control adds a random direction to the corrupted state with the same norm as the transfer displacement. Within-language transfer is the diagonal of the 3 × 3 matrix.

Recovery is sum(patched margin - corrupt margin) / sum(clean margin - corrupt margin). Margins compare the clean label to logsumexp of the other two labels. Aggregate first; nonpositive denominators produce missing recovery. Confidence intervals resample underlying logical instance IDs. The H1 contrast uses the fixed middle layer and a [0.8, 1.2] ratio margin. H2 uses the first quarter of layers and reports a subset matched on token-length gaps (8-token tolerance); this is approximate matching, not causal isolation of morphology. H3 requires both continuations to be eligible with different clean answers, and compares the smaller of their two advantages over unrelated controls. A positive effect at both continuations supports premise transfer rather than fixed answer copying.

The competence-selected subset is not representative of all problems. Check full baseline accuracy, number of selected cases, control effects, denominator and intervals. Low-accuracy override or all-selection runs are exploratory. The pilot is for feasibility; do not tune thresholds on held-out results. No external translated benchmark, attention-head scan or SAE analysis in this initial version.

## Cloud CPU feasibility run (December 2026)

The published [report](REPORT.md) describes the reduced experiment, which is not the full pilot. Use Python 3.12 and the validated installed-package pins in `requirements-cloud-cpu.txt` rather than the root CUDA dependency configuration on CPU. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
uv pip install -r 01-cross-lingual-logic/requirements-cloud-cpu.txt
uv pip check
python -m pytest -q
export OMP_NUM_THREADS=9 MKL_NUM_THREADS=9 OPENBLAS_NUM_THREADS=1
cd 01-cross-lingual-logic
python -m logic_study run --profile smoke --run-dir runs/cloud-smoke --model Qwen/Qwen3-0.6B-Base --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device cpu --dtype bfloat16 --batch-size 8 --n-dev 5 --n-test 10 --max-instances 1 --selection all --allow-low-accuracy
python -m logic_study run --profile pilot --run-dir runs/cloud-pilot --model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --device cpu --dtype bfloat16 --batch-size 8 --n-dev 10 --n-test 15 --max-instances 4 --layer-stride 14
python validate_real_model.py --output runs/precision-checks.json
python export_cloud_results.py --run runs/cloud-smoke --output results/cloud-2026-12-24
python export_cloud_results.py --run runs/cloud-pilot --output results/cloud-2026-12-24
```

The BF16 smoke is expected to stop at the prefix/full state check on the tested CPU; do not lower the check tolerance. The FP32 smoke replay completed all 216 exploratory interventions. For a precision-correct smoke, replace `--dtype bfloat16` and `--run-dir runs/cloud-smoke` with `--dtype float32` and `--run-dir runs/cloud-smoke-fp32`. Export with `python export_cloud_results.py --run runs/cloud-smoke-fp32 --output results/cloud-2026-12-24/smoke-fp32`. The primary pilot is expected to stop at the 60% development gate. Do not override this gate for research. `sanity_checks.json` records actual control errors even on failure. `baseline_summary.csv` includes ID-bootstrap accuracy intervals and top-logit tie rate. Open `cloud-results.ipynb` from this study directory; it reads committed compact results. Run the default cells without downloading models. Full inference is optional, via the commands above. The root CUDA `uv.lock` remains unvalidated (no CUDA in cloud).
