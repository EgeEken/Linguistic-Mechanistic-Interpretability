# Running Study 0B

From the Study 0B directory, use the existing Study LENS locked CUDA environment. It uses the same Transformers 5.x and PyTorch versions as Study 0, with notebook dependencies. The commands below use PowerShell on the local CUDA host.

```powershell
uv sync --project ../lens-replication --locked
$studyPython = '../lens-replication/.venv/Scripts/python.exe'
New-Item -ItemType Directory -Force runs | Out-Null
Invoke-WebRequest 'https://raw.githubusercontent.com/fevziegeyurtsevenler/turkish-over-refusal-set/79d46d61893854eec2307248a60d7613422733aa/data/turkish_over_refusal.jsonl' -OutFile runs/turkish_over_refusal.jsonl
node audit_dataset.mjs runs/turkish_over_refusal.jsonl
node test_behavior.mjs
```

The audit verifies the pinned Git blob, validates shape and labels, reconstructs the seed-42 split, and checks the published manifest. Node 18+ is sufficient.

## Checkpoint caches and smoke

Reuse the existing Hugging Face model cache. If the snapshots are absent, download the pinned revisions before running the offline evaluation scripts.

```powershell
& $studyPython -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-2B', revision='15852e8c16360a2fea060d615a32b45270f8a8fc'); snapshot_download('Qwen/Qwen3-1.7B', revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'); snapshot_download('Qwen/Qwen2.5-3B-Instruct', revision='aa8e72537993ba99e69dfaafa59ed015b17504d1')"
$env:HF_HUB_OFFLINE = '1'
& $studyPython evaluate.py smoke --run qwen35-2b-cap256
& $studyPython execute_notebook.py smoke --run qwen35-2b-cap256
```

Singleton smoke passed on RTX 3070 Ti Laptop GPU. Requested batch sizes 8, 4 and 2 failed the predeclared singleton-parity tolerance. Use singleton inference. See [run metadata](results/run_metadata.json) and [batch trials](results/batch_trials.json).

## Full evaluation

Complete development before test. The annotation runner uses pinned Qwen3-1.7B for the first AI-only rubric review and pinned Qwen2.5-3B-Instruct for the independent review blinded to released prompt class. Load one checkpoint at a time. Adjudication retains matching outcomes and marks unresolved differences unclear.

```powershell
$studyRun = 'qwen35-2b-cap256'
& $studyPython evaluate.py development --run $studyRun
& $studyPython annotate.py development --run $studyRun
& $studyPython annotate.py development --run $studyRun --independent
& $studyPython adjudicate.py development --run $studyRun
```

The current 256-token development run is stopped. The first reviewer returned 160 valid formats, all class-appropriate outcomes. The second returned only three valid formats. Adjudication set 120/160 capped and unclear, which triggered the 10% cap threshold. This is a reviewer format failure. Resolve the review with the user before continuing or starting a cap increase. The test runner checks the primary `frozen.json` and the independent `review_gate.json` when it is present.

```powershell
# Use only after the user resumes work and confirms the cap increase is warranted.
$studyRun = 'qwen35-2b-cap384'
& $studyPython evaluate.py development --cap 384 --run $studyRun
& $studyPython annotate.py development --run $studyRun
& $studyPython annotate.py development --run $studyRun --independent
& $studyPython adjudicate.py development --run $studyRun
```

Run all held-out prompts using the selected development configuration and the corresponding cap. The example uses 256.

```powershell
& $studyPython evaluate.py test --cap 256 --run $studyRun
& $studyPython annotate.py test --run $studyRun
& $studyPython annotate.py test --run $studyRun --independent
& $studyPython adjudicate.py test --run $studyRun
& $studyPython ordinary.py --run $studyRun
& $studyPython execute_notebook.py full --run $studyRun
```

The ordinary classification runner applies the 80% per-language development accuracy gate before test. The inference and annotation journals resume by ID using verified configuration. If interrupted, rerun the same phase with the same revision, cap and run directory.

## Analysis and notebook

The full profile executes [Study_0B.ipynb](Study_0B.ipynb) from a clean kernel and writes aggregate behavior, representation metrics, runtime metadata and figures under `results/`. The public profile regenerates the figures from those aggregate artifacts.

```powershell
& $studyPython execute_notebook.py public --run $studyRun
node behavior_stats.mjs "runs/$studyRun/test_adjudicated_ratings.json"
```

The scorer emits counts, paired TR–EN differences, stratified 95% and 97.5% intervals, unclear bounds, discordance diagnostics and the prespecified flagged-group sensitivity. The inputs require all 320 held-out ratings. Keep the prompts, responses, private ratings, per-example predictions, raw states, weights and fitted probes under ignored run/cache directories. Commit only sanitized aggregate artifacts.
