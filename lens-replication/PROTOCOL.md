# Study LENS protocol — draft

## Source and replication scope

Use Zhao et al., arXiv:2410.04407v2 (May 2025), Section 2.2 and Appendix A, plus the official circle-hit/Lens code. Compare v1 against v2 and record the pinned upstream commit. Do not silently conflate paper variants. Inspect the released dataset provenance and license before copying data.

The paper fits a decomposition to the matrix of language centroids. For L languages the shared component is one-dimensional and the language-specific rank is at most L-1. These ranks and orthogonality are imposed by the algorithm. They are not empirical findings about the dimensionality of semantic information. Test the interpretation on data not used to fit the decomposition.

Reconcile paper/code differences explicitly: Appendix A's printed centering divisor differs from the code's number-of-languages divisor; inspect pseudoinverse orientation and projection convention as well. Use source-faithful code as a labeled reference and verify the intended mathematical objective. Test numerical reconstruction, rank, orthogonality, pseudoinverse behavior, and projector idempotence. Do not silently fix the paper or reuse buggy batching and sample selection.

## Experiments

A. Original setup, new model. Use the released 300-per-language EN/ZH probing data if license/provenance permit. Match template and last-token extraction as closely as possible. Use Qwen3.5-2B in BF16 and native chat format (thinking disabled). Record differences from the original model and preprocessing. For faithful reproduction of geometry on an original checkpoint, start with the smallest feasible original model (Phi-3.5-mini) and test VRAM; report offloading/quantization as distinct conditions. Do not describe a Qwen-only comparison to published numbers as evidence of change over time.

B. Language extension. Fit the original method on EN/ZH/FR/TR with equal sample counts and separately compare EN/ZH and EN/FR/TR. Use the same content IDs when comparing language subsets where parallel data permit. Keep the original non-parallel Aya protocol separate from a matched parallel fit; the latter controls topic distributions. Use reviewed public parallel data with independent held-out content (e.g. FLORES or suitable parallel instruction data). Verify language coverage and dataset revisions before use. Prevent cross-language content leakage and duplicates between splits.

C. Independent validation. Compare the estimated shared axis, language-specific span, full residual and complement. Include same-rank random orthonormal projections with repeated seeded draws and a centered-centroid baseline. Fit on development only. Measure held-out language-ID balanced accuracy and cross-language paired semantic discrimination/retrieval using identical candidate sets and a predefined metric appropriate for one-dimensional projections (avoid degenerate rank-one cosine; use projected distance). Compare correct parallel pairs to matched mismatched content. Include permutation/shuffled pair null. Report uncertainty over content IDs and fit-split stability. Evaluate layer depth descriptively and freeze a primary layer/aggregation on development. Assess robustness to prompt suffix, length, padding, truncation and template differences. A common chat suffix or language centroid can induce an apparent shared axis without representing meaning.

D. Capability context. Evaluate a small objectively scored parallel multilingual task set on the same languages and model, with competence and parse rates. Where feasible run the same evaluation on an original-paper checkpoint. Compare measured gaps and geometry; report cross-model associations descriptively. A four-language single-model comparison cannot establish historical progress, training distribution causality or a universal pivot. English-versus-Chinese pivot effects require a predefined operational measure; merely changing the pivot in an otherwise identical subspace does not change its geometry.

E. Optional LSM. Only after the geometry phase, propose a bounded enhancement experiment with the paper's representation objectives, pinned baseline, matched training budgets and held-out capability/language-fidelity measures. Require a no-change baseline and an ordinary adaptation control. Check English/Chinese retention and target-language changes. Precompute frozen reference representations only if verified equivalent. Estimate peak VRAM before training; 8 GiB is a hard constraint. A LoRA or reduced-layer implementation is a labeled adaptation, not exact reproduction. Defer until the user chooses the training extension.

## Candidate falsifiable hypotheses

- L1: The fitted EN/ZH language-specific direction generalizes to unseen examples better than same-rank random controls for language discrimination. Failure means the direction is not reliably language-informative under the chosen protocol.
- L2: The shared axis distinguishes matched translation content from mismatched content on fresh parallel examples better than rank-one random controls. Failure means the centroid decomposition alone does not support a semantic interpretation; it does not mean the model has no shared semantic representations.
- L3: Both properties generalize to a four-language fit that includes FR/TR. Report each language and pair; require predefined coverage, not just an average driven by EN/ZH.
- L4 (exploratory): Geometry differs with measured language capability gaps across the tested checkpoints. No causal or historical claim without matched comparisons. Pivot-dependent enhancement is a separate experimental hypothesis if stage E runs.

Before evaluating the final holdout, write a frozen protocol version with primary metrics, effect thresholds, dataset size, layer, multiplicity correction, grouped resampling and stopping rule. Select these on development data only. Do not use the fact that centroid reconstruction is exact at rank L-1 as a test of L1-L3.

## Notebook deliverable

LENS.ipynb is the main artifact. Explain the question and original algorithm with equations and small code cells, load the data/model, extract representations, reproduce the bilingual method, extend it, test held-out interpretations and show measured capability context. Include reproducible figures and a results summary. Keep heavy I/O and resumability in small helpers. Provide smoke/full modes, dependency lock, fixed revisions and clean-kernel execution evidence. Use the existing HF cache. No model downloads duplicated without checking storage. Report optional sections as not run. Publish sanitized executed outputs and compact supporting statistics; no full activation dumps.

The first pass should implement and validate A-C. D can follow with a bounded benchmark. E is optional. Do not conflate an inference-only LSP replication with reproduction of the paper's enhancement gains.
