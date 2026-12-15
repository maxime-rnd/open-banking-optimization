# Classifier optimization beyond prompt engineering

Updated: 2026-12-15. Research proposal, not measured results. Complement to [TODO.md](TODO.md) and [PROGRESS.md](PROGRESS.md); existing WP IDs remain unchanged.

## Scope and protocol

Compare a generative LLM API, a typed decision API (Jev-style or Tev when available), and classical/local classifiers. Mac M4 with 24 GB unified memory supports CPU training, retrieval and small local models. API capabilities must be verified; do not assume logits, deterministic behavior, fine-tuning, or native examples. Use the OpenAI Python SDK for model and embedding requests, named deployments and immutable prompt releases. Hold the question fixed except explicit label/input interventions. No new dependencies are installed by this document.

Complexity is implementation effort, not predicted gain. Sections 1–6 are low, 7–11 moderate, 12–16 advanced, 17–20 research-heavy. All references are starting points, not claims of verified gains on banking data. Prefer established papers and package documentation; recent Jev-specific preprints in TODO need independent verification.

Current synthetic data has four fixed merchant sectors (not 36 confirmed business categories), 1,000 train / 200 eval / 300 test plus 300 external test. B01/B02 already score 1.0 on repeated merchants; use those runs for wiring, not evidence of improvement. Before comparing methods, add realistic ambiguity and a richer development set with merchant-grouped or chronological splits; reserve independent calibration and stacking data. Never tune on either test set. Preserve label IDs and UUID-level outputs. Keep prompt, model, input and ordered candidate hashes, seed, split, costs, retries and code revision. Primary metric: macro-F1, with accuracy, class recall, paired bootstrap CI, p95 latency, calls and cost. Add ECE/Brier/NLL only for valid probabilities and risk-coverage for abstention. Low-FPR metrics need adequate negatives. Reuse matching B04/B07 controls, budget API calls before execution.

## Complexity-ordered methods

### 1. Input normalization and feature selection (Low)

**Approach:** Compare raw text, normalized text, merchant extraction, amount/sign, dates and JSON versus compact text. Keep raw text as a fallback; never infer merchant sector from the target.

**Experiment:** Ablate each of the five fields; compare raw vs normalized and combined. Fit normalization rules on train only.

**References and packages:** [scikit-learn feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html), [Optuna](https://optuna.org/)

**Resources/applicability:** Both; CPU; one call.

### 2. Merchant lookup and exact-match memory (Low)

**Approach:** Build a train-only dictionary of normalized merchant aliases and empirical label counts. Fall back on the classifier for unseen or ambiguous merchants.

**Experiment:** Compare exact lookup, majority label and lookup with minimum support; report seen/unseen merchant results separately.

**References and packages:** [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)

**Resources/applicability:** Both; CPU; zero or one call.

### 3. Label representation (Low)

**Approach:** Compare bare label IDs, names, definitions, inclusions and exclusions. Keep IDs and taxonomy fixed. This is not automated instruction optimization, but overlaps WP2.

**Experiment:** Freeze question; ablate descriptions and counterexamples on confused pairs.

**References and packages:** [Label-description training](https://arxiv.org/abs/2305.02239) (training study, inference transfer unproven).

**Resources/applicability:** Both; one call.

### 4. Output scoring and constrained classification (Low)

**Approach:** For generative LLMs compare parsed text, enum-constrained outputs and class continuation scores. For decision APIs use native choices. Do not equate schema validation with constrained decoding.

**Experiment:** Compare valid rate, macro-F1 and latency; inspect tokenizer and multi-token label bias. Missing logprobs remain missing.

**References and packages:** [Grammar-constrained decoding](https://arxiv.org/abs/2305.13971), [Outlines](https://github.com/dottxt-ai/outlines)

**Resources/applicability:** LLM primarily; native decision choices as control.

### 5. Prior and contextual bias correction (Low)

**Approach:** Estimate class preference from content-free inputs or a representative development batch; divide scores by estimated prior and renormalize where justified.

**Experiment:** Compare uncorrected and corrected scores; test stability across class order and batch composition. Never estimate from sealed test in primary protocol.

**References and packages:** [Calibrate Before Use](https://arxiv.org/abs/2102.09690), [Batch Calibration](https://arxiv.org/abs/2309.17249)

**Resources/applicability:** Both if scores available; offline correction after extra probes.

### 6. Confidence calibration and thresholds (Low)

**Approach:** Fit temperature, sigmoid, isotonic or multiclass calibration on separate development rows. Temperature scaling alone preserves argmax. Optimize thresholds or expected cost separately.

**Experiment:** Measure ECE, NLL, Brier, macro-F1 and risk-coverage; compare against raw scores and global threshold.

**References and packages:** [Temperature scaling](https://arxiv.org/abs/1706.04599), [Dirichlet calibration](https://arxiv.org/abs/1910.12656), [scikit-learn calibration](https://scikit-learn.org/stable/modules/calibration.html)

**Resources/applicability:** Both with compatible scores; CPU.

### 7. Lexical and semantic retrieval (Moderate)

**Approach:** Retrieve train examples or merchant evidence with TF-IDF, BM25 and frozen embeddings; combine rankings, optionally diversify with MMR. Keep retrieval and inference independent.

**Experiment:** Compare random/stratified and nearest-neighbor examples; sweep k and token budget; exclude duplicates and self-matches.

**References and packages:** [KATE](https://arxiv.org/abs/2101.06804), [Learning to Retrieve Prompts](https://arxiv.org/abs/2112.08633), [Sentence Transformers](https://www.sbert.net/), [FAISS](https://github.com/facebookresearch/faiss)

**Resources/applicability:** Both if context accepts examples; local indexing; one call.

### 8. Dynamic candidate selection (Moderate)

**Approach:** Use a lexical, embedding or supervised retriever to select plausible classes before native choice or LLM classification. An omitted true label is an unrecoverable error unless a fallback expands the menu.

**Experiment:** Sweep K=3,5,10,20,all where feasible; compare oracle inclusion, recall@K, conditional accuracy and end-to-end accuracy. Adapt K by margin.

**References and packages:** [scikit-learn nearest neighbors](https://scikit-learn.org/stable/modules/neighbors.html), [LightGBM](https://lightgbm.readthedocs.io/)

**Resources/applicability:** Both; CPU plus one decision.

### 9. Decision decomposition (Moderate)

**Approach:** Compare full multiclass, one-vs-rest, pairwise, hierarchical and error-correcting output codes (ECOC). For 36 classes all-pairs needs 630 binary decisions; start with shortlisted pairs. Semantic binary partitions must be meaningful.

**Experiment:** Measure per-node errors and total calls; compare fixed and confusion-derived hierarchy; use pairwise coupling rather than treating independent binary scores as a normalized distribution.

**References and packages:** [ECOC](https://arxiv.org/abs/cs/9501101), [Pairwise coupling](https://www.jmlr.org/papers/v5/wu04a.html), [scikit-learn multiclass](https://scikit-learn.org/stable/modules/multiclass.html)

**Resources/applicability:** Both; native binary decision where supported.

### 10. Test-time augmentation and voting (Moderate)

**Approach:** Generate meaning-preserving views (raw, normalized, structured, merchant-focused), classify each and aggregate. Unlike sampling, input augmentation can diversify deterministic decision models.

**Experiment:** Compare hard vote, mean compatible calibrated scores and individual views at equal call budget. Audit transformations for label changes.

**References and packages:** [STTA](https://pmc.ncbi.nlm.nih.gov/articles/PMC10773867/), [Self-consistency](https://arxiv.org/abs/2203.11171) (reasoning-specific reference).

**Resources/applicability:** Both; 2-5 calls.

### 11. Selective prediction and conformal sets (Moderate)

**Approach:** Abstain on uncertain predictions or return a set of likely classes. Conformal coverage requires assumptions such as exchangeability; external merchant shift can break them.

**Experiment:** Report coverage at target accuracy, AURC, set size and empirical coverage separately by split; compare against simple margin threshold.

**References and packages:** [Selective classification](https://arxiv.org/abs/1705.08500), [Adaptive prediction sets](https://arxiv.org/abs/2006.02544), [MAPIE](https://mapie.readthedocs.io/)

**Resources/applicability:** Both with suitable scores; CPU.

### 12. Hybrid model ensemble and stacking (Advanced)

**Approach:** Fuse TF-IDF, embedding classifier, LLM and decision model predictions. Train logistic or LightGBM stacker on out-of-fold predictions or dedicated holdout. Use class-aligned scores and explicit missingness.

**Experiment:** Compare best single model, hard/soft vote, learned class weights and stacking. Measure disagreement and oracle accuracy ceiling.

**References and packages:** [scikit-learn StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html), [LightGBM](https://lightgbm.readthedocs.io/)

**Resources/applicability:** Both; offline training and multiple inference calls.

### 13. Learned error correction (Advanced)

**Approach:** Train a correctness detector or residual classifier using class scores, margins, lexical features, amount, embeddings and model disagreement. Apply correction only when validation supports it.

**Experiment:** Compare unconditional stacker, conditional override and confused-pair specialists; count corrected errors versus newly introduced errors.

**References and packages:** [Learning to Defer](https://arxiv.org/abs/2006.01862), [scikit-learn](https://scikit-learn.org/)

**Resources/applicability:** Both; CPU; requires held-out predictions.

### 14. Adaptive routing and cascades (Advanced)

**Approach:** Send easy transactions to local ML, hard ones to decision API or LLM. Learn escalation using predicted benefit, cost and uncertainty rather than confidence alone.

**Experiment:** Compare fixed thresholds, learned router and always-use-each-model controls; plot macro-F1 versus calls, cost and p95 latency.

**References and packages:** [FrugalGPT](https://arxiv.org/abs/2305.05176), [RouteLLM](https://arxiv.org/abs/2406.18665), [RouteLLM code](https://github.com/lm-sys/RouteLLM)

**Resources/applicability:** Both; CPU router; variable calls.

### 15. Data quality and active learning (Advanced)

**Approach:** Use out-of-fold disagreement and confident learning to flag suspicious annotations; prioritize ambiguous or diverse examples for human review.

**Experiment:** Compare random annotation selection with entropy, disagreement and diversity at equal annotation budget. Never automatically replace gold labels with teacher predictions.

**References and packages:** [Confident Learning](https://arxiv.org/abs/1911.00068), [Cleanlab](https://github.com/cleanlab/cleanlab), [modAL](https://github.com/modAL-python/modAL)

**Resources/applicability:** Both; CPU; requires human labels.

### 16. Specialized embeddings and contrastive learning (Advanced)

**Approach:** Train an embedding encoder on same-class pairs and hard negatives, then reuse it for KNN, linear classifier, retrieval and candidate selection. Avoid relying only on merchant identity.

**Experiment:** Compare frozen encoder, SetFit, supervised contrastive training and hard-negative mining on unseen merchants.

**References and packages:** [SetFit](https://arxiv.org/abs/2209.11055), [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362), [SetFit code](https://github.com/huggingface/setfit)

**Resources/applicability:** Local M4; start with small encoders and modest batches.

### 17. Knowledge distillation (Research-heavy)

**Approach:** Train a small student from ground truth plus teacher hard labels or soft distributions. Separate human labels from pseudo-labels and only use compatible normalized teacher distributions.

**Experiment:** Compare supervised student, single/multi-teacher distillation and confidence-filtered pseudo-labeling at equal training size; report student throughput and generalization.

**References and packages:** [Knowledge distillation](https://arxiv.org/abs/1503.02531), [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301), [Transformers](https://github.com/huggingface/transformers)

**Resources/applicability:** Both as teachers; local small student; API terms and data permissions apply.

### 18. Parameter-efficient adaptation (Research-heavy)

**Approach:** Fine-tune a locally available small encoder or quantized generative model with LoRA. Remote API weight access is not assumed. Keep this distinct from black-box optimization.

**Experiment:** Compare frozen baseline, supervised adaptation and distillation with equal labeled data; measure memory, throughput and external accuracy.

**References and packages:** [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314), [MLX-LM](https://github.com/ml-explore/mlx-lm), [PEFT](https://github.com/huggingface/peft)

**Resources/applicability:** Local M4 24 GB unified memory; start small, profile before scaling; QLoRA CUDA recipes are not directly portable.

### 19. Graph and temporal context (Research-heavy)

**Approach:** Build a graph of transaction description similarities or merchant aliases; propagate labels from training nodes. Customer histories and recurrence require additional identifiers and past-only context.

**Experiment:** Compare nearest-neighbor and graph propagation; test inductive unseen-merchant behavior. Keep temporal features causal and avoid test graph leakage in the primary evaluation.

**References and packages:** [Label propagation](https://scikit-learn.org/stable/modules/semi_supervised.html), [GraphSAGE](https://arxiv.org/abs/1706.02216), [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)

**Resources/applicability:** Local CPU for small graphs; advanced graph training optional.

### 20. Joint system optimization (Research-heavy)

**Approach:** Search selected representations, K, classifier, aggregation, calibration and routing jointly. Optimize quality and cost/latency as separate objectives; avoid combinatorial API explosion.

**Experiment:** Compare sequential tuning versus budget-matched multi-objective search. Freeze finalists and run ablations before sealed test evaluation.

**References and packages:** [Optuna multi-objective tutorial](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html), [DSPy](https://github.com/stanfordnlp/dspy)

**Resources/applicability:** Both; local search controller; bounded API budget.

## Recommended implementation sequence

1. Verify live endpoints and data/taxonomy prerequisites D01, D04, I01, I02, I06. Reuse B01/B02 and complete B03/B04/B07/B10 as applicable.
2. Start with methods 1, 2, 4 and 8: input ablation, lookup, native choices vs generation, and candidate retrieval. Map to WP2/WP3/WP4 where relevant.
3. Evaluate methods 5, 6, 9, 10 and 11 against frozen controls (WP4–WP7). Prioritize shortlist decomposition over exhaustive pairs.
4. Add methods 12–15 only when reliable held-out prediction artifacts exist (WP5–WP7). Start with logistic stacking and simple threshold cascade.
5. Explore methods 16–19 after the black-box baselines, then 20 (WP8). Do not train on sealed test data.

## Acceptance criteria

For each method retain a configuration, reproducible command, per-row predictions, comparable report, paired uncertainty, resource measurements, limitations and keep/drop decision. Do not mark an experiment done before evidence exists. A gain must survive a richer development dataset and final external evaluation; no numerical improvement is promised. Run Ruff and ty plus focused tests when implementing code; this proposal itself changes documentation only.
