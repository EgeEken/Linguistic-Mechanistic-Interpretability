# AGENTS.md

## Scope and workflow

- Read the root README and the current study HANDOFF.md. Check the latest files, local outputs and Git history before assuming the handoff is current.
- Work on `research`. Never publish to `main` or `research-plans`, merge, or open a PR without a separate request.
- Treat every requested implementation, experiment or analysis pass as authorized to commit and push its relevant changes. Do not ask for separate permission. Honor an explicit user instruction to defer publication.
- The four current studies live under `studies/`. Use the numbering in the root README. Start with 01. The old numbered directories preserve earlier pipelines and evidence. Keep LENS as the notebook reference. Study 0 and Gaperon are archived. Safety (0B) remains separate and paused.
- In guided sessions the user runs the notebook locally. Start from the latest actual output. Explain one prediction and the next informative cell. Leave GPU execution to the user unless asked. A request for guidance alone does not request edits or publication.
- Follow unexpected findings on development data. State the competing explanations and the smallest test that separates them. Record why a plan changed. Keep exploratory results distinct from confirmation.
- Keep public READMEs short. Include research questions, methods, hypotheses, evidence and references. Keep study handoffs in the corresponding HANDOFF.md. Put user-facing execution commands in the study run guide.
- Add study-level AGENTS.md only for instructions specific to that study.
- Use ASD-STE100-inspired English for agent documentation: short sentences, active voice, one action per instruction, consistent terms. Keep technical names and exact identifiers. No filler.
- Make focused changes. Prefer simple code. Avoid speculative abstractions, redundant fallbacks and unnecessary comments.

## Required Git handoff

- At the start of a repository pass, check the branch, working tree and index. Fetch origin and inspect origin/research. Preserve local changes. If working through the GitHub connector, verify the remote base and compare the prospective commit before updating the branch.
- After a research pass, update REPORT.md with evidence, limitations and the next step. Keep RUN.md and HANDOFF.md current. At study close, include RESULTS.pdf and its source. Use clear figures and plain English. Label failed competence checks and null results accurately.
- Commit code, executed research notebooks, tests, validated lockfiles, reproducible analysis scripts, concise aggregate tables, figure files and necessary non-sensitive run metadata. Use stable study-relative paths. Put reviewable results outside ignored run directories.
- Include test commands and outcomes, checkpoint identifiers and revisions, dataset hashes, seeds, sample counts, uncertainty estimates, and links between reported claims and supporting artifacts. Label preliminary, failed, skipped and unverified work explicitly.
- Keep raw run caches, activation tensors, weights, credentials, private messages, personal paths and other sensitive data outside Git. Sanitize all published artifacts. Do not commit unrelated user changes.
- Review the staged diff and check artifact sizes before commit. Commit coherent partial work and a factual handoff if a pass is blocked.
- Push the relevant commit or commits to origin/research. Fetch and verify the remote commit SHA. Do not force-push or overwrite concurrent changes.
- Return the pushed commit SHA, GitHub links to the report and figures, validation status and unresolved issues in the final response. If publication fails, report the exact blocker and the local commit SHA. Do not claim a push succeeded without verification.

## Research notebooks

- A starter may contain unexecuted cells and open questions. Use an executed Jupyter notebook as the final research deliverable for each study. Keep REPORT.md as a concise review index and durable summary.
- Make the notebook readable from top to bottom. Explain the research question, each hypothesis, mathematical definitions, dataset, controls, code, figures and interpretation in adjacent Markdown and code cells.
- Expose the scientific computation in cells. Use focused helpers for model loading, resumable inference, caching and repeated plumbing. Do not reduce the notebook to calls to opaque experiment scripts.
- Show the setup, model and data revisions in one place. Start with a few examples. Add a full run only when justified. Keep the environment locked. Use relative paths and existing model caches.
- Support clean-kernel Run All for the public primary analysis. Use explicit optional sections for costly extensions. Keep cache reuse verifiable by configuration hashes. Label cached versus newly computed results.
- Show executed, sanitized aggregate outputs and figures in the committed notebook. Do not embed private data, large arrays, raw response dumps or model weights. Keep reviewable aggregate tables outside ignored runs.
- Validate a smoke execution from a clean kernel. Run the full protocol before claiming completion. Record runtime, hardware, dependencies and any manual steps.
- Define a falsifiable primary claim and its competing explanations. Freeze metrics, controls, holdout and stopping rules before held-out inference. Treat exploratory findings as hypotheses for a fresh holdout. Report null results and failed gates. Do not seek significance by changing the protocol after evaluation.
- Separate a reproduction of the published method from new-model replication, language extension and methodological critique. A mathematically enforced property is not independent evidence for a semantic interpretation.

## Environment

- Use the locked `lens-replication` environment for new study 01. The root `pyproject.toml` applies to the original Studies 1–4. Study 0 has a separate locked environment for Transformers 5.x. Study LENS uses a separate environment or explicitly compatible Study 0 dependencies without changing the root pin. Avoid duplicating model caches. Generate `uv.lock` via `uv sync`; commit the lockfile after resolution and validation. Use [uv](https://docs.astral.sh/uv/guides/integration/pytorch/). Python 3.11 initially; verify dependency compatibility before locking.
- Use CUDA PyTorch and [Transformers](https://huggingface.co/docs/transformers/). Start with native forward hooks. Use [NNsight](https://nnsight.net/) if it simplifies interventions.
- Use [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) only after model support and logit parity checks.
- Use JSON/CSV, exhaustive truth tables, NumPy, Matplotlib and scikit-learn. Use wordfreq for external word-frequency proxies.
- No model finetuning in initial studies. Use [PEFT](https://huggingface.co/docs/peft/) only for an explicit adaptation experiment.
- Target RTX 3070 Ti Laptop GPU (8 GB VRAM), 32 GB RAM. Load one model at a time. Prefer BF16/FP16, short prompts and inference mode. Cache selected activations on CPU. Avoid quantization unless necessary; report it separately.

## Model selection

- New study 01 starts with the post-trained Qwen/Qwen3.5-2B from LENS. Other new studies choose on task competence. The following defaults only describe the original pipelines. Studies 0, 0B and LENS: Qwen/Qwen3.5-2B (post-trained) primary. Study 0B may use a smaller post-trained model only for a documented resource fallback; freeze checkpoint choice on development. Study 0 uses Qwen3-1.7B (post-trained) as a comparator. Study LENS may use an original-paper checkpoint as a separately labeled replication anchor. Studies 1–4 primary: Qwen/Qwen3-1.7B-Base. Smoke: Qwen/Qwen3-0.6B-Base. Study 2/4 also use Kumru (Mistral) and Study 4 CroissantLLM (Llama). Never interchange states between models.
- Qwen3 uses standard GQA transformer blocks. Qwen3.5 uses hybrid Gated DeltaNet and gated full attention (3:1). Residual patching remains feasible; attention-head analysis and state/cache interventions need architecture-specific checks.
- [Qwen-Scope](https://huggingface.co/collections/Qwen/qwen-scope) provides pretrained residual-stream SAEs for Qwen3-1.7B-Base. Use only if feature-level work is justified.
- Check baseline competence and no-op hook parity before interpreting interventions. Use identical logical instances and equivalent prompts. Record base vs post-trained status. Do not select by desired patching result.
- Sources: [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base), [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base), [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base).

## Experiment protocol

- Group by the independent event, concept or logical instance. Keep EN/FR/TR and symbolic variants together in every split. Verify ground truth independently of model outputs. Manually check templates.
- For entailment tasks, keep entailment, contradiction and unknown distinct. Counterbalance answer labels. Check tokenization in context.
- Establish task competence before causal analysis. Report all-instance accuracy and selection criteria for intervention subsets.
- Align semantic positions. Patch premises before downstream rules/questions when testing inference. Choose relevant controls such as within-language, unrelated, same-answer and norm-matched comparisons. Verify identity/no-op patches.
- Report raw paired differences. If using normalized recovery, aggregate before normalization and flag near-zero denominators. Bootstrap whole independent sets, keeping translations together.
- Separate probe evidence from causal evidence. Do not infer identical circuits from shared information. Do not infer pretraining causality from unmatched models.
- Set thresholds, exclusion rules and analysis choices on development data before held-out evaluation.
- Record model revision, dataset seed, prompt/template version, library versions, dtype, hardware and intervention settings. Save per-example metrics and aggregate results. Keep large weights/caches outside Git. Publish compact reviewable aggregate results under the study directory.
- The original Studies 1–4 reuse the original Study 1 runner. Reuse in new notebooks is optional. Study 0 uses read-only hidden-state extraction and a separate fictional-rule benchmark. Study 0B uses a separate environment and released bilingual safety benchmark; use only read-only observational analysis and keep the raw responses, fitted safety probes and activations private. Shared CLI/probes/analysis live in research_shared. Keep separate run directories per study, model and config.
- Run small tests before full sweeps. Report failures, null results and untested claims. Keep handoff notes factual: status, changed files, evidence, next step.
