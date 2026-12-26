# Study 3: Natural language vs symbolic reasoning

> Original study 3. See [03-shared-inference](../studies/03-shared-inference/HANDOFF.md) for current work on `research`.

## Idea

If we find evidence for a shared representation of logic between languages in Study 1, it would be interesting to see if that representation extends to formal notation too. Does the model treat a logical problem given in symbols similarly to one given in natural language? We don't need to assume the model has an internal symbolic language to test this.

## Dataset

Reuse logical instances from [Study 1](../01-cross-lingual-logic/) with an extra symbolic version of each problem. For example:

| Format | Problem |
|---|---|
| EN | If P is true, Q is true. P is true. Does Q follow? |
| FR | Si P est vrai, Q est vrai. P est vrai. Q en découle-t-il ? |
| TR | P doğruysa Q doğrudur. P doğrudur. Q'nun doğru olduğu çıkar mı? |
| Symbols | P → Q; P ⊢ Q? |

Use both ASCII and Unicode notation with a short legend and matched demonstrations. Also vary symbols and entity names, valid/invalid inference and number of steps. Keep answer labels fixed across formats within a problem and counterbalance across problems. Ground truth comes from truth tables or SymPy for propositional entailment.

Start with Qwen3-1.7B; if it can't reliably solve the symbolic inputs, simplify the task or try another checkpoint before doing representation experiments. A further experiment could use arithmetic expressions vs multilingual word problems with matched operations and operands.

## Hypotheses

H1: Representations at aligned premise boundaries become more similar between equivalent natural language and symbolic inputs in intermediate layers, relative to unrelated problems matched for answer and token length.

H2: A linear probe trained on symbolic inputs can decode premise polarity or intermediate truth values in held-out natural language problems above chance, and vice versa. It should generalize to unseen variable names and logical templates.

H3: Patching an intermediate symbolic premise into a natural language problem changes its conclusion in the expected direction more than an unrelated symbolic patch matched for final answer. The effect should also work with different downstream rules.

## Experiments

1. Establish baseline performance for all four formats.
2. Compare layer-wise representational similarity (cosine similarity on centered states and representational similarity matrices), including same-answer and same-structure controls. Check cross-format probe transfer.
3. Run symbolic-to-natural and natural-to-symbolic activation patches at the end of the premise, before the remaining rule/question, using Study 1's recovery metric. Compare to within-format patching and unrelated controls.

There is already work on abstract activation spaces for reasoning, so the main contribution here would be a direct bidirectional interchange test between symbolic and natural language premises, including Turkish. Shared representations would not prove that the model literally manipulates formal symbols internally.

## Running the experiment

[Setup, run commands and output files](RUN.md). No experimental results yet.

## Relevant papers

- [Maraia et al. (EMNLP 2026), Abstract Activation Spaces for Content-Invariant Reasoning in Large Language Models](https://aclanthology.org/2026.emnlp-main.2168/): uses abstract syllogisms to learn activation transformations that reduce content-driven reasoning errors. Probably the closest prior work; the direct premise transfer experiment needs to be distinct from this.
- [Maraia et al. (EACL 2026), Can Activation Steering Generalize Across Languages?](https://aclanthology.org/2026.eacl-long.125/): transfer of logical steering across languages.
- [Dumas et al. (ACL 2025), Separating Tongue from Thought](https://aclanthology.org/2025.acl-long.1536/): causal transfer of concepts between languages.
