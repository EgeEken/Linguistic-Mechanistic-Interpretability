# Reproduce the Gaperon pilot

Run from this directory on Linux x86-64. The study has its own CPU lock. The notebook runs offline after installation and recomputes all public analyses from the small CSV tables. It does not rerun inference.

```bash
uv sync --locked --python 3.12
uv run --locked python checks.py
SMOKE=1 uv run --locked python execute.py
uv run --locked python execute.py
```

The smoke notebook uses two saved articles to exercise the formulas. The full analysis rewrites the notebook, summary and figures. The executor launches a clean in-process IPython kernel because the cloud runtime disallowed TCP and IPC socket binding. Standard Jupyter Run All also uses paths relative to this directory.

## Fresh model pass

Use a fresh checkout or move the previous runs directory aside. Run the stages in order. Never reuse partial results with different settings. The script downloads about 4.1 GB of model and SAE files plus FLORES-200. Review the [model terms](https://huggingface.co/almanach/Gaperon-1.5B-ckpts) and [data license](https://huggingface.co/datasets/facebook/flores) before use. Do not publish the text or weights here.

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --locked python assets.py
uv run --locked python preview.py
uv run --locked python pilot.py
uv run --locked python parity.py
uv run --locked python discover.py
SMOKE=1 uv run --locked python baseline.py
SMOKE=1 uv run --locked python intervene.py
SMOKE=1 uv run --locked python export.py
uv run --locked python baseline.py
uv run --locked python intervene.py
uv run --locked python export.py
uv run --locked python execute.py
```

Review the six development outputs before interpreting the aggregate measures. Discovery uses 32 dev articles even for the intervention smoke. The inference smoke uses two development articles. Full evaluation uses 64 disjoint devtest articles. The baseline and intervention scripts check the context gate. All model stages write temporary data to runs. The full export overwrites public measurements.

## Inputs and checks

- [Gaperon-1125-1B](https://huggingface.co/almanach/Gaperon-1125-1B) revision `88384b237c3d82a1ddc6bea53cf6d9a5b47204db` returned HTTP 401 for config. The authors' public [step 880000](https://huggingface.co/almanach/Gaperon-1.5B-ckpts/tree/8b2f9657a669bbf565a3065066d775847ffad1ca) revision `8b2f9657a669bbf565a3065066d775847ffad1ca` lists identical Hub file objects for all seven shared files including weights, tokenizer and config. Verified weight SHA-256 `16ff2c4646b2bc434dfa4b9fe02dba7b361b427b00e96d31a71963928acc3e6c`. Base Llama architecture, 1,498,482,688 parameters. No training.
- [Gaperon-Scope-1B-V5_extra](https://huggingface.co/almanach/Gaperon-Scope-1B-V5_extra) revision `672597c1f45c4ffd00bcedd8be20c8915478ed8b`. Use layer_08, blocks.8.hook_resid_post, width 65,536, FP32 JumpReLU. [assets.py](assets.py) pins the subdirectory and checksums. No other SAE or analysis fixtures are needed.
- [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200), NLLB Team, CC BY-SA 4.0. Original archive SHA-256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`. Use English, French and Turkish Latin-script files. IDs are zero-based context line indices. [Sampling](passages.py) and [decisions](PROTOCOL.md) specify splits, filters and seeds.
- The cloud pass fetched the pinned files directly and set GAPERON to the local model directory, SCOPE to the SAE file directory and FLORES to the archive path. The equivalent Hub download helper was added for replication. It was not used for the original transfer. With verified local files, set these three environment variables and skip assets.py.

## Measured run

Python 3.12.16, Torch 2.16.0+cpu, Transformers 4.57.3, NumPy 2.5.5, 9 visible Xeon Platinum 8573C CPUs, 3 Torch threads, 9.7 GiB RAM, no CUDA. Warm 6×23 padded prefill ran at 32.3 tokens/s. The 36×22 development batch reached 34.8 tokens/s. Torch reported a temporary allocation failure for the non-contiguous development logits slice and completed with its internal fallback. Evaluation uses contiguous hidden states. Discovery took 82 s, baseline including swapped references 186 s and interventions including SAE diagnostics 208 s. Timings exclude loading and downloads. An initial Qwen3-0.6B-Base hardware check contributed no study data.

The original inference environment was assembled with uv before locking. The separate lock resolved and installed successfully. Checks, development parity and clean-kernel smoke and full analyses passed with the lock. The 64-article inference pass was not repeated under the new environment. The two-article cached vs full check gave zero absolute NLL difference and exact same-shape first-prediction invariance under swapping future inputs. The no-op pre-hook matched exactly. Comparing one-position and six-position calls changed some first-token log probabilities by up to 0.235 nats in BF16. Compare patches and SAE edits only to one-position references, and zero ablations only to six-position references. Do not mix them.

[articles.csv](results/articles.csv) contains own and other-context mean log probabilities, first and later losses and three scalar detector responses per target. The feature column names the detector, and z_en through z_tr index the context. [patches.csv](results/patches.csv) records each directed contrast. [controls.csv](results/controls.csv) uses the flattened index 32 × layer + head. [screen.csv](results/screen.csv) stores all 512 gradient scores. [summary.csv](results/summary.csv) reports bootstrap estimates. The pooled PPL exponentiates pooled NLL.
