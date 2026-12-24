# LENS replication and extension — findings and handoff

- **Question:** Does LENS separate language identity from meaning in a modern small multilingual model, and can individual sparse autoencoder (SAE) features provide a more interpretable decomposition?
- **Scope:** Qwen3.5-2B (post-trained), English–Turkish as the main study, English–French as a comparison. Inference-only LSP replication and SAE extension.
- **H1 (language dependence):** LENS's shared direction is less language-dependent than unrestricted random directions, but *more* language-dependent than random directions orthogonal to the learned language direction, on average in both pairs.
- **H2 (language identity):** An Aya-fitted one-dimensional language direction distinguishes the two languages almost perfectly on unseen FLORES+ sentences (ROC-AUC approximately 1 across layers).
- **H3 (translation correspondence):** LENS beats unrestricted random directions, but has no reliable average advantage over orthogonal random directions in either pair. Middle layers generally show stronger correspondence.
- **H4 (SAE language identity):** Published Qwen SAE feature 11863 achieves AUC 1.0 on unseen EN–TR FLORES+ sentences.
- **H5 (SAE correspondence):** Published SAE feature 11114 scores 0.7582 versus 0.6180 for the layer-12 LENS direction on held-out translations. Its advantage over LENS is uncertain, and probes suggest a definition/category-related feature.
- **Custom SAE training:** Own 8K/32K SAEs improve last-token reconstruction over the base SAE and beat layer-12 LENS on H5; neither reliably beats the published SAE on H5.
- **Main conclusion:** Orthogonality explains much of the shared-direction advantage; sparse features enable more specific interpretations, not proof of semantics or causal utility.
- **Status:** Geometry and initial SAE experiments executed, results saved in [LENS.ipynb](LENS.ipynb). No original-checkpoint reproduction, LSM training, causal interventions or downstream capability evaluation yet.

## Method and controls

- Model: frozen [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, BF16. Extract last-token residual-stream states from all 24 layers (2048 dimensions), with chat template, generation suffix and thinking disabled (prompt boundary, not generated reasoning). Layer-12 hook parity checked.
- Fit on non-parallel [Aya](https://huggingface.co/datasets/CohereLabs/aya_dataset), revision `f9ea04583f02a8f86404ff6c58bf75fe637df8a2`, 300 examples per language, concatenating question and supplied answer. Manually replaced 11 mislabeled sampled EN rows using recorded IDs; reran inference (not a dataset-wide audit).
- Evaluate on [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus), revision `678db6d442be1fba659c835c24dffb50e079ce38`, dev split, 997 aligned translations per pair. EN–TR and EN–FR each have separate Aya fits. Seed 42.
- Use the original LENS rank-1 centroid decomposition (SVD and pseudoinverse); normalize the shared vector and orient the language vector toward TR/FR. Shared and specific directions are orthogonal by construction, with equal projected fit centroids along the shared direction; neither fact is evidence of semantics. The shared vector is the common centroid component, not the whole orthogonal complement.
- Controls: 256 unit random directions and their 256 projected, renormalized language-orthogonal counterparts per layer. H1 uses the two-sample KS statistic (lower = more similar marginal distributions); H2 ROC-AUC; H3 uses `S = 1 - MSE(matched translations) / MSE(all off-diagonal pairs)` (higher = better correspondence; **not retrieval accuracy**). Random directions can retain translation information.

## LENS results

Layer-averaged estimates, paired article-cluster bootstrap (500 resamples, 95% percentile intervals). H1 advantage = baseline median KS minus LENS KS; H3 advantage = LENS S minus baseline median S. Positive favors LENS.

| Metric / comparison | EN–TR estimate [95% CI] | EN–FR estimate [95% CI] |
|---|---:|---:|
| H1 vs random | +0.1383 [0.1205, 0.1515] | +0.1241 [0.1109, 0.1379] |
| H1 vs orthogonal random | −0.0601 [−0.0738, −0.0458] | −0.0358 [−0.0479, −0.0232] |
| H2 ROC-AUC | 1.0000 [1.0000, 1.0000] | 0.9997 [0.9995, 0.9999] |
| H3 vs random | +0.0993 [0.0753, 0.1227] | +0.1071 [0.0807, 0.1336] |
| H3 vs orthogonal random | +0.0008 [−0.0238, 0.0236] | +0.0055 [−0.0210, 0.0318] |

Visuals: activation heatmaps, PCA, interactive scatterplots, translation links, layer animation, spread analysis and H1–H3 plots. Late layers show tighter clusters along the language axis (descriptive). Cleaned Turkish script rerun reproduced findings. Linear/quadratic log-token-length adjustment largely preserves middle-layer H3 but affects layer 1. Near-zero H3 advantage over orthogonal controls does not imply absence of semantic information.

## SAE extension (EN–TR, layer 12)

Published [Qwen-Scope SAE](https://huggingface.co/Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_100), revision `027267657257a8d490296286e8fab41e1c1a1a3d`, `layer11.sae.pt` (zero-based), 32768 features, TopK 100. Trained on the base model; applied here to the post-trained model. Initial Aya reconstruction is reasonable across all token positions (centered reconstruction R² = 0.694 on 1350 token activations) but poor for the final prompt token.

H4 selects on Aya, evaluates on FLORES+. H5 selects by S on 502 discovery pairs (article-grouped seed-42 split), tests on 495; eligible features have ≥5% activity and nonzero variance in both languages. Published SAE: 189 eligible, feature 11114, discovery S = 0.8146, evaluation S = 0.7582; length-adjusted S = 0.7548. Held-out LENS S = 0.6180, random median = 0.4441, orthogonal median = 0.4758; discovery-selected best random/orthogonal = 0.6882/0.6798. Activity-matched SAE controls (50 features) have median S = 0.3354.

| Published SAE vs baseline | Mean bootstrap advantage [95% CI] |
|---|---:|
| LENS | +0.1275 [−0.0533, 0.2616] |
| Activity-matched SAE median | +0.4100 [0.2440, 0.5228] |
| Best random | +0.0565 [−0.1175, 0.1771] |
| Best orthogonal | +0.0655 [−0.0990, 0.1780] |

1000 paired article-cluster resamples, fixed features. SAE beats LENS in 93.9% of resamples, but CI includes zero. Feature 11114 activates for definitions (including false ones) and questions more than ordinary facts in both languages (3 topics, manual probes); may encode construction/style, not truth.

### Training SAEs on the post-trained model

Additional Aya prompts disjoint by exact text from probing (seed 43): up to 300 train/50 validation per language, skip >512 tokens, balance 76,834 layer-12 training token states. 8192/32768 features, ReLU TopK-100, centered encoder, unit decoder columns, AdamW (3e-4, batch 256), 3 epochs, seed 42. RTX 3070 Ti laptop: 19/48 s training excluding extraction; MSE 0.005422→0.003240 and 0.005182→0.002848.

Held-out Aya reconstruction, centered R² = 1 − squared reconstruction error / centered total squared deviation (called explained variance in notebook):

| SAE | EN all tokens | TR all tokens | EN last token | TR last token |
|---|---:|---:|---:|---:|
| Published 32K base | 0.7292 | 0.6771 | −0.5000 | −0.8021 |
| Own 8K | 0.7231 | 0.6983 | 0.4850 | 0.4866 |
| Own 32K | 0.7300 | 0.7039 | 0.5312 | 0.5287 |

Equal-width custom SAE reduces last-token MSE by ~69% EN/~74% TR (derived from R², same validation data). All-token performance is similar. Data and encoder differences confound base vs post-training comparison.

| Method | H4 feature / AUC | H5 feature / held-out S |
|---|---:|---:|
| LENS layer 12 | direction / 0.9999 | direction / 0.6180 |
| Published SAE | 11863 / 1.0000 | 11114 / 0.7582 |
| Own 8K | 5068 / 0.9798 | 656 / 0.8007 |
| Own 32K | 25868 / 0.9917 | 24603 / 0.7649 |

| Own SAE | vs published SAE (95% CI) | vs LENS (95% CI) |
|---|---:|---:|
| 8K | +0.0560 [−0.0607, 0.2192] | +0.1835 [0.1159, 0.2507] |
| 32K | +0.0198 [−0.0987, 0.1915] | +0.1474 [0.0784, 0.2174] |

1000 paired article-cluster resamples. Reconstruction quality does not guarantee higher H5. SAE selection uses parallel supervision, unlike LENS fitting: not a fully matched method comparison.

## Interpretation, limitations and next work

[LENS (2024/25)](https://arxiv.org/abs/2410.04407v2) motivates language subspace manipulation (LSM) training to align shared representations/separate language-specific ones. Our results motivate orthogonal controls for LSM and feature-level SAE interventions. SAEs (used since 2023) are an alternative decomposition, not a chronological successor. No causal or downstream improvement demonstrated. Related: [2025 follow-up](https://arxiv.org/abs/2505.15257), [Qwen-Scope (2026)](https://arxiv.org/abs/2605.11887).

Limitations: one model, pairwise not universal invariance; no EN–ZH or older checkpoint. Prompt suffix, syntax, topic and style may drive signals. No fresh devtest, multiple seeds, exhaustive label/near-duplicate audit or multiplicity correction; CIs conditional on fitted/selected directions. Custom SAEs are exploratory.

Next: research paper; for further experiments, freeze selections and test on devtest, repeat SAE seeds/check dead features, compare ablation/steering with norm-matched controls (task accuracy and language fidelity separately). LSM or matched historical experiments needed for training/historical claims.

**Reproduction and artifacts:** [notebook](LENS.ipynb), [multilingual script](lens_multilingual.py), [uncertainty script](lens_uncertainty.py), [run guide](RUN.md), [original protocol](PROTOCOL.md), [upstream code](https://github.com/circle-hit/Lens). Results transcribed from the committed notebook and reported runs at `b67e1df00d5358392ccad34967c1aecf1d6537c9`. No new inference or clean-kernel rerun was performed for this report. Upstream code commit still needs pinning.
