# Gaperon replication and causal tests

Run in language-heads/ on Linux x86-64. [Followup.ipynb](Followup.ipynb) is the executed follow-up analysis. The article measurements are public. Model weights, SAE weights, token sequences, per-position residuals and key/value caches are excluded. [The pilot](PILOT.md) and its commands remain below.

## Turkish competence audit

Work in language-heads/ with the same CPU lock. The [executed notebook](Competence.ipynb) reads the published measurements. The smoke profile checks the same small input tables with 200 resamples and skips writes. Full execution uses 10,000 resamples. Neither requires weights.

```bash
uv sync --locked --python 3.12
SMOKE=1 NOTEBOOK=Competence.ipynb uv run --locked python execute.py
NOTEBOOK=Competence.ipynb uv run --locked python execute.py
```

[Review the continuations](competence/README.md) before reading the keyed data. Download review.html and open it locally for scoring. A native review is pending. Keep local ratings private.

### Repeat model inference

Use the following sequence for a fresh run. The scripts use local directories from GAPERON and QWEN if set. Otherwise they use the pinned Hub snapshots. The cloud run downloaded the five required files per model from the pinned revisions and used local paths. With a fresh cache, allow approximately 6.5 GB for these two models. No SAE or FLORES download is needed.

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --locked python competence/generate.py gaperon
uv run --locked python competence/generate.py qwen
uv run --locked python competence/score.py gaperon
uv run --locked python competence/score.py qwen
uv run --locked python competence/score.py gaperon --comparison
uv run --locked python competence/review.py
uv run --locked python competence/checks.py
NOTEBOOK=Competence.ipynb uv run --locked python execute.py
```

- [model.py](competence/model.py) pins the two source revisions. It checks SHA-256 for weights and tokenizer before loading. Gaperon uses the verified step-880000 snapshot documented below. [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) uses revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. Its weight SHA-256 is `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`.
- [generate.py](competence/generate.py) uses 20 left-padded prompts per batch, sorted by token count. Greedy generation stops at EOS or 48 new tokens. It uses default input special tokens, no chat template, no sampling or anti-repetition adjustment. Only the prompt, padding and terminal EOS are omitted from the decoded output. Preserve leading spaces, fragments and empty responses. [review.py](competence/review.py) rebuilds the three Markdown pages, key and self-contained scoring file. Python random seed 731 determines A/B order.
- [score.py](competence/score.py) scores complete suffixes, including a leading space and final period. Batches of 32 sequences have right padding strictly after the scored inputs. The causal mask prevents attention to those later pads. Only target positions go through the vocabulary projection. We sum FP32 log probabilities. The notebook verifies row order, targets, margins, stimulus hashes and fixed-bias cancellation. Bootstrap seed 732. See the [frozen protocol](competence/PROTOCOL.md) and [exploratory supplement](competence/EXPLORATORY.md).
- SHA-256 of prompts.tsv is `22c372676ae99c457acb0fc7a996640c67db210cb960e8619d8f3efcb3d2f25e`, pairs.tsv is `60985dfa2fc2eef0ca70d53d812c0b3c848d88606d32c0e37c3948ac0e106919` and comparison.tsv is `5dd4e90fe9c118194a6a2ad34115feba3a447117a7e97fdcc35285180e7e9971`.
- The audit used Python 3.12.16, Torch 2.16.0+cpu, Transformers 4.57.3, BF16, three Torch threads per job, nine visible Xeon Platinum 8573C CPUs and 9.7 GiB RAM. No GPU. Generation and scoring overlapped in separate processes. Preserve the batch shapes when comparing BF16 runs. Tiny rounding changes can alter a greedy trajectory.

Generation took 322 seconds on Gaperon and 439 seconds on Qwen. Turkish choice scoring took 107 and 208 seconds respectively. The additional English and French Gaperon scoring took 174 seconds. Timings include model loading and local verification, excluding downloads.

Both generation smoke checks matched the direct greedy first tokens. All three likelihood runs matched independent full-forward cross-entropy on the toy cases with maximum absolute error zero. All 720 target sequences passed the token alignment checks. Smoke and full notebook executions completed six code cells each. The figure matched the saved PNG. The blind-page checks matched all 120 decoded texts and model assignments. A separate local DOM test checked navigation, rating entry, storage and JSON round-trip logic. The installed Chromium launcher lacked its executable, so browser rendering and native file dialogs were not verified.

## Recompute statistics and figures

```bash
uv sync --locked --python 3.12
uv run --locked python checks.py
uv run --locked python follow_checks.py
SMOKE=1 NOTEBOOK=Followup.ipynb uv run --locked python execute.py
NOTEBOOK=Followup.ipynb uv run --locked python execute.py
```

By default the notebook smoke checks the first four saved articles and 200 bootstrap draws. The full run uses 64 and 10,000. It writes [estimates.csv](followup/estimates.csv) and five PNG files, then stores executed cells. Normal Run All uses the same working directory. The position heatmap is an aggregate over the full input table even in smoke mode. The illustrative sentences are fixed.

## Regenerate inference

Reuse the pinned assets below. Set GAPERON, SCOPE and FLORES for local copies, or use assets.py once with those variables unset. The pilot itself need not be rerun. Keep its saved controls.csv in place to verify the exclusion list. From a fresh checkout, use the following order.

```bash
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
uv run --locked python assets.py
uv run --locked python follow_examples.py
uv run --locked python follow_length.py
export SMOKE=1
uv run --locked python follow_cache.py
uv run --locked python follow_heads.py
uv run --locked python follow_sae.py
uv run --locked python follow_spelling.py
uv run --locked python follow_export.py
FOLLOW_DATA=runs/follow_smoke NOTEBOOK=Followup.ipynb uv run --locked python execute.py
unset SMOKE
uv run --locked python follow_cache.py
uv run --locked python follow_heads.py
uv run --locked python follow_sae.py
uv run --locked python follow_spelling.py
uv run --locked python follow_export.py
NOTEBOOK=Followup.ipynb uv run --locked python execute.py
```

The inference smoke uses four dev articles. Its private directory is runs/follow_smoke. The main pass writes runs/follow. Regenerate each stage after changing the setup. The prefill signature checks the protocol, primary code for loading, sampling and caching, pilot exclusion table and lockfile. It does not hash the intervention source or protect against mixing later outputs after manual edits. Use only locally generated caches. The release commit identifies the exact scripts.

- [follow_data.py](follow_data.py) reconstructs the original dev and devtest exclusions using the verified archive. It concatenates available preceding sentences in order within an article, then takes the last 32 context tokens. Scoring uses the same BOS, terminal period, joint tokenization check and natural leading space as the pilot.
- [follow_cache.py](follow_cache.py) checks the identity of the cached suffix against the direct full forward pass at each batch. Replay uses the original Llama blocks 9–15, rotary position indices, causal mask, final norm and full output vocabulary. The six residuals from block 8 are unaffected by any downstream edit.
- [follow_heads.py](follow_heads.py) intervenes on query-head output slices before the attention output projection. Norm controls match the size of the clean joint contribution at each of three layers and six positions before rounding. The chosen random seed is 4150 plus the zero-based batch index. The head draw seed is 414. [follow_checks.py](follow_checks.py) verifies the vectorized masks against explicit slicing.
- [follow_sae.py](follow_sae.py) uses the SAE encoder and decoder in FP32, with BF16 model residuals. Removal is local to the specified positions. Matching uses the two closest nonzero decoder-contribution norms per active period among all other features except the three language features. The two rescaled variants retain only the direction of each matched contribution. Random seed 416. The Turkish restoration task uses all articles at once with a one-position replay. Compare it only to its own clean and edited scores.
- [follow_spelling.py](follow_spelling.py) compares token and spelling variants. For punctuation, replay the final token with the same prefix. For ş and s, replace the penultimate token and replay that token plus the period. For folding, re-encode the decoded Turkish window with plain letters, preserving BOS and extracting the final real token before padding. [follow_examples.py](follow_examples.py) uses 16 separate authored examples. Both scripts stop after block 9 and read hidden_states[9], the residual after block 8.
- [follow_length.py](follow_length.py) is a post hoc comparison of 16 and 32 tokens on 24 separate dev articles (seed 418). It excludes the 44 pilot dev URLs and four development smoke URLs. Run this and the illustrative probes once outside smoke mode. The notebook reads both from followup/ in either profile.
- [follow_export.py](follow_export.py) publishes compact tables. Use [the table dictionary](followup/README.md) to trace a number back to individual paired examples.

### Measured follow-up run

We reused the local assets and study lock on the CPU configuration below. The 64-article prefill and baseline took 302 seconds. The head experiments took 959 seconds after loading. The SAE edits and restorations took 355 seconds. The spelling and ending probes took 194 seconds. These stages used two Torch threads for the head and SAE sweeps and three for prefill and spelling. Timings are for the main runs and omit separate smoke, illustration and development checks.

Both checks.py and follow_checks.py passed. The model smoke used four dev triplets before full evaluation. All four full batches matched direct clean NLL exactly on the six scored tokens. Repeated Turkish conditions in the subset and multilingual runs agreed exactly. Later-only edits preserved the first prediction. Reinserting clean outputs into clean states and edited outputs into edited states preserved their respective scores. The original period replay preserved all 192 binary detector decisions. Development smoke, public-table smoke and full analyses each completed 18 code cells with five figures in fresh in-process kernels.

## Reproduce the Gaperon pilot

Run from this directory on Linux x86-64. The study has its own CPU lock. The notebook runs offline after installation and recomputes all public analyses from the small CSV tables. It does not rerun inference.

```bash
uv sync --locked --python 3.12
uv run --locked python checks.py
SMOKE=1 uv run --locked python execute.py
uv run --locked python execute.py
```

The smoke notebook uses two saved articles to exercise the formulas. The full analysis rewrites the notebook, summary and figures. The executor launches a clean in-process IPython kernel because the cloud runtime disallowed TCP and IPC socket binding. Standard Jupyter Run All also uses paths relative to this directory.

### Pilot model pass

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

### Shared inputs and checks

- [Gaperon-1125-1B](https://huggingface.co/almanach/Gaperon-1125-1B) revision `88384b237c3d82a1ddc6bea53cf6d9a5b47204db` returned HTTP 401 for config. The authors' public [step 880000](https://huggingface.co/almanach/Gaperon-1.5B-ckpts/tree/8b2f9657a669bbf565a3065066d775847ffad1ca) revision `8b2f9657a669bbf565a3065066d775847ffad1ca` lists identical Hub file objects for all seven shared files including weights, tokenizer and config. Verified weight SHA-256 `16ff2c4646b2bc434dfa4b9fe02dba7b361b427b00e96d31a71963928acc3e6c`. Base Llama architecture, 1,498,482,688 parameters. No training.
- [Gaperon-Scope-1B-V5_extra](https://huggingface.co/almanach/Gaperon-Scope-1B-V5_extra) revision `672597c1f45c4ffd00bcedd8be20c8915478ed8b`. Use layer_08, blocks.8.hook_resid_post, width 65,536, FP32 JumpReLU. [assets.py](assets.py) pins the subdirectory and checksums. No other SAE or analysis fixtures are needed.
- [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200), NLLB Team, CC BY-SA 4.0. Original archive SHA-256 `b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`. Use English, French and Turkish Latin-script files. IDs are zero-based context line indices. [Sampling](passages.py) and [decisions](PROTOCOL.md) specify splits, filters and seeds.
- The cloud pass fetched the pinned files directly and set GAPERON to the local model directory, SCOPE to the SAE file directory and FLORES to the archive path. The equivalent Hub download helper was added for replication. It was not used for the original transfer. With verified local files, set these three environment variables and skip assets.py.

### Measured pilot run

Python 3.12.16, Torch 2.16.0+cpu, Transformers 4.57.3, NumPy 2.5.5, 9 visible Xeon Platinum 8573C CPUs, 3 Torch threads, 9.7 GiB RAM, no CUDA. Warm 6×23 padded prefill ran at 32.3 tokens/s. The 36×22 development batch reached 34.8 tokens/s. Torch reported a temporary allocation failure for the non-contiguous development logits slice and completed with its internal fallback. Evaluation uses contiguous hidden states. Discovery took 82 s, baseline including swapped references 186 s and interventions including SAE diagnostics 208 s. Timings exclude loading and downloads. An initial Qwen3-0.6B-Base hardware check contributed no study data.

The original inference environment was assembled with uv before locking. The separate lock resolved and installed successfully. Checks, development parity and clean-kernel smoke and full analyses passed with the lock. The 64-article inference pass was not repeated under the new environment. The two-article cached vs full check gave zero absolute NLL difference and exact same-shape first-prediction invariance under swapping future inputs. The no-op pre-hook matched exactly. Comparing one-position and six-position calls changed some first-token log probabilities by up to 0.235 nats in BF16. Compare patches and SAE edits only to one-position references, and zero ablations only to six-position references. Do not mix them.

[articles.csv](results/articles.csv) contains own and other-context mean log probabilities, first and later losses and three scalar detector responses per target. The feature column names the detector, and z_en through z_tr index the context. [patches.csv](results/patches.csv) records each directed contrast. [controls.csv](results/controls.csv) uses the flattened index 32 × layer + head. [screen.csv](results/screen.csv) stores all 512 gradient scores. [summary.csv](results/summary.csv) reports bootstrap estimates. The pooled PPL exponentiates pooled NLL.
