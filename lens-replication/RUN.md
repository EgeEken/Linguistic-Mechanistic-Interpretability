# Reproduction and run status

Working directory: `lens-replication/`. Python 3.11, uv, locked PyTorch 2.8.0 CUDA 12.8 and Transformers 5.12.0. Original experiments ran on a 3070 Ti laptop GPU. FLORES+ requires accepting dataset access and authenticating with Hugging Face.

```powershell
uv sync --locked
uv run hf auth login
uv run python lens_multilingual.py --languages tr fr
uv run python lens_uncertainty.py --languages tr fr --bootstrap 500
```

Select the project's `.venv` kernel for [LENS.ipynb](LENS.ipynb). Run cells in order; activation extraction is expensive and some notebook cells are exploratory, so inspect caches before rerunning. The notebook and report record source revisions; the notebook resolves some dataset revisions dynamically, so pin those recorded in [REPORT.md](REPORT.md) for a strict rerun. Use `--no-legacy-cache` on the multilingual script to regenerate instead of importing legacy notebook activation arrays.

- Notebook: executed results, interactive plots and SAE experiments. Model is offloaded before custom SAE training. For continuation after kernel restart, restore data/activation variables and SAE class definitions, then load the saved state dicts (if present).
- Local ignored caches: `runs/aya_activations_clean.npz`, `runs/flores_dev_678db6d4_activations.npz`, `runs/sae_pilot_layer12/` (token activations, validation data, `sae.pt`, `sae_32k.pt`).
- Multilingual outputs: `runs/lens_multilingual/` (pair/layer CSVs, metadata, H1/H3 figures, orthogonal-control heatmaps).
- Uncertainty outputs: `runs/lens_multilingual/validation/` (bootstrap and length-sensitivity CSVs, metadata and figures).
- Seeds: 42 for probing, controls, split, bootstrap and SAE training; 43 for sampling additional Aya SAE prompts. See the notebook and scripts for exact sampling and hyperparameters.

**Validation status:** Turkish rerun with cleaned activations, French comparison, bootstrap/length checks, layer-12 hook parity and both custom SAE runs were completed by the author. The report summarizes their saved results; a clean-kernel Run All, fresh environment install and full independent reproduction have not been verified. Local ignored artifacts are not guaranteed to be present on a new machine.
