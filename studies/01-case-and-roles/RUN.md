# Running the first example locally

Use the same CUDA kernel as [LENS](../../lens-replication/RUN.md). Close other GPU notebooks before loading the checkpoint. The first cell needs only Python.

## Get the branch

In an existing clone, start with `git status` and preserve any local edits. From the repository root, fetch and switch to the branch.

```sh
git fetch origin
git switch research
```

If the local branch already existed, check `git status -sb`. Use `git pull --ff-only origin research` on a clean, behind-only branch. For a fresh clone use `git clone --branch research https://github.com/EgeEken/Linguistic-Mechanistic-Interpretability.git`.

## Select the kernel

If the LENS kernel already works, reuse it. Otherwise run this **from the repository root** with [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked --project lens-replication --python 3.11
```

Open [Case_and_roles.ipynb](Case_and_roles.ipynb) in VS Code or Jupyter. Choose `lens-replication/.venv` as the interpreter. On Windows the interpreter ends in `Scripts/python.exe`. The interpreter at the repository root uses a different Transformers version.

- The [lock](../../lens-replication/uv.lock) supplies PyTorch 2.8.0 with CUDA 12.8 and Transformers 5.12.0. Use BF16, one example at a time.
- The [post-trained checkpoint](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) and tokenizer use revision `15852e8c16360a2fea060d615a32b45270f8a8fc`. The existing Hugging Face cache is reused. Missing files require network access. No LENS corpora or activations are needed.
- The notebook uses the native non-thinking chat template. It displays the rendered prompt and tokenization before loading weights. Check the printed GPU and package versions.

## First session

Run sections 1–3. Share the eight unedited outputs and anything odd about the prompts with the chat using [this handoff](HANDOFF.md). Section 4 compares the two noun continuations and plots the eight margins. A clean run of the starter ends there. Sections 5–6 are plans. The notebook does not access a holdout, train a model or swap activations.

Record local runtime, peak GPU memory and any setup changes when available. Model execution and resource use for this notebook remain unverified.
