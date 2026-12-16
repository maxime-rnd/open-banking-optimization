# Open Banking Optimization · Research tracker

Updated 2026-12-16 · [Run history](PROGRESS.md) · [Working conventions](AGENTS.md)

**Research question.** Which changes to questions, labels and decision rules transfer between a generative LLM and Jev at equal inference cost? Start with black-box APIs and no fine-tuning.

**Implementation status, 2026-12-16.** [Study CLI](experiments/STUDIES.md) and [configuration](configs/study.toml) cover WP1-WP3. Numbered checkboxes track completed studies, excluding smoke tests on synthetic subsets. See PROGRESS.md for pilot results.

- [x] Package TXT prompt versions, configuration snapshots and request caps.
- [x] Pilot 20 generated questions per target, two-way transfer, definition variants and train-only retrieval.
- [x] Pilot tree-guided, feedback-guided and deterministic feature generation.
- [ ] Expand the merchant vocabulary and run grouped validation across merchants and time.
- [ ] Verify on Jev, calibrate pricing and run full paired sweeps across seeds.

**Next session.** Start R06 and R03. In parallel, define the category contract in D01. Do not spend API credits until the cache and budget checks pass.

| Track | Verified at last update | Next evidence |
|---|---|---|
| Reading | 0/22 core, 0/13 supplementary reviews recorded | First two reading notes |
| Data | 1,800 labeled synthetic rows, four merchant sectors | D01 business taxonomy |
| Baselines | 2/10 measured, B03-B10 tested with mock SDK responses | Extend local SDK smoke tests to full cohorts |
| WP1-WP7 | 0/79 numbered experiments | Expand pilots to unseen merchants and Jev |
| WP8 | Pending individual results | Shortlist and ablation report |

Check a box only when evidence is linked in [PROGRESS.md](PROGRESS.md). Mark blocked or skipped items inline with the reason. Update counts and date together. Reuse an existing control whenever its inputs and configuration match. Record negative results too.

## 1. Reading queue

First pass in order: R06, R03, R05, R04, R08, R13, R15, then R23-R26. Read remaining papers before their corresponding experiment. A checked link alone does not count as a review. Treat recent Jev preprints as hypotheses to verify. R26 was located through search, but direct retrieval failed.

For each review use the existing project notes or link a short note from the log. Capture problem, hypothesis, algorithm, reported change vs baseline, dataset, API calls or compute, weight access, code URL or absence, LLM and Jev applicability, and a proposed experiment with a failure criterion.

### Prompt optimization

- [ ] R01 · [Large Language Models Are Human-Level Prompt Engineers](https://arxiv.org/abs/2211.01910) · APE. Generate and rank instructions for E1.03.
- [ ] R02 · [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409) · OPRO. Feed scores back into E1.04.
- [ ] R03 · [Automatic Prompt Optimization with "Gradient Descent" and Beam Search](https://arxiv.org/abs/2305.03495) · ProTeGi. Turn error groups into edits for E1.05.
- [ ] R04 · [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) · DSPy. Separate task signatures from optimizers in WP1.
- [ ] R05 · [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695) · MIPRO. Jointly select instructions and examples for E1.07.
- [ ] R06 · [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) · GEPA. Keep diverse prompt candidates for E1.06 and E2.07.
- [ ] R07 · [TextGrad: Automatic "Differentiation" via Text](https://arxiv.org/abs/2406.07496) · TextGrad. Assign errors to individual components in E1.08.

### Labels and examples

- [ ] R08 · [The Benefits of Label-Description Training for Zero-Shot Text Classification](https://arxiv.org/abs/2305.02239) · Label-description training. Separate training effects from inference-only changes in WP2.
- [ ] R09 · [What Makes Good In-Context Examples for GPT-3?](https://arxiv.org/abs/2101.06804) · Example similarity. Design the E3.06 nearest-neighbor control.
- [ ] R10 · [Learning To Retrieve Prompts for In-Context Learning](https://arxiv.org/abs/2112.08633) · Prompt retrieval. Compare learned selection with E3.05.
- [ ] R11 · [Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity](https://arxiv.org/abs/2104.08786) · Ordering. Measure variance over permutations in E3.12.

### Calibration and robustness

- [ ] R12 · [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690) · Contextual calibration. Define content-free controls for E6.04.
- [ ] R13 · [Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering](https://arxiv.org/abs/2309.17249) · Batch calibration. Specify batch composition for E6.05.
- [ ] R14 · [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) · Temperature scaling. Define the calibration split for E6.06.
- [ ] R15 · [Beyond temperature scaling: Obtaining well-calibrated multiclass probabilities with Dirichlet calibration](https://arxiv.org/abs/1910.12656) · Dirichlet. Check data needs for E6.09.
- [ ] R16 · [POSIX: A Prompt Sensitivity Index For Large Language Models](https://arxiv.org/abs/2410.02185) · POSIX. Design meaning-preserving variants for E6.03.

### Prediction and decisions

- [ ] R17 · [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) · Self-consistency. Match sampling budgets for E5.01.
- [ ] R18 · [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176) · FrugalGPT. Price escalation paths in WP7.
- [ ] R19 · [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665) · RouteLLM. Choose router targets for E7.05.
- [ ] R20 · [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) · Selective classification. Define the risk-coverage curve for E7.10.
- [ ] R21 · [Conformal Risk Control](https://arxiv.org/abs/2208.02814) · Conformal risk control. Check assumptions under external shift for E6.11.
- [ ] R22 · [Thresholding Classifiers to Maximize F1 Score](https://arxiv.org/abs/1402.1892) · F1 thresholds. Specify classwise threshold validation for E7.07.

### Jev and typed decision models · supplementary preprints

- [ ] R23 · [Typed Decision Models: An Early Evidence Audit and Evaluation Checklist](https://arxiv.org/abs/2609.32160) · Evidence audit. Document which Jev claims are reproducible through the API.
- [ ] R24 · [AdaMenu: Query-Adaptive Menus for Decision Models over Large Label Spaces](https://arxiv.org/abs/2611.19005) · AdaMenu. Select candidate count in E4.09.
- [ ] R25 · [When Can You Trust a Jev Probability? Typed Decision Models as Measurements](https://arxiv.org/abs/2612.07552) · Jev probabilities. Check when reported confidence predicts correctness.
- [ ] R26 · [TableJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification](https://arxiv.org/abs/2612.09765) · TableJEV. Vary field serialization and examples in WP3.
- [ ] R27 · [LLM-as-Jev: LLMs Are Already Jev-Style Decision Models -- When and How to Fine-Tune Them](https://arxiv.org/abs/2610.02076) · LLM-as-Jev. Separate API-only comparisons from weight access.
- [ ] R28 · [More Choices, Fewer Decisions: Ordinal-Scale Bias in JEV-like Direct-Decision Models](https://arxiv.org/abs/2609.38827) · Ordinal bias. Test whether findings transfer to unordered labels.
- [ ] R29 · [Are AI Decision Models Biased? A Case Study of Jev](https://arxiv.org/abs/2610.19619) · Bias study. Build matched perturbation pairs for E6.03.
- [ ] R30 · [Jev in the Wild: A Data-Driven Analysis of the Jev Model's Functionality, Applications and Ecosystem](https://arxiv.org/abs/2609.30216) · Jev in the Wild. Identify comparable tasks and limitations.
- [ ] R31 · [Benchmarking candidate coverage and rejection policy transfer in typed decision models](https://arxiv.org/abs/2610.03387) · Candidate coverage. Separate retrieval misses from classification errors in WP4.
- [ ] R32 · [Labels Override Definitions in Jev-Style Typed Decision Models](https://arxiv.org/abs/2610.02586) · Label conflicts. Swap names while holding definitions fixed in E2.06.
- [ ] R33 · [Typed Decision Models under Prevalence Shift and Label Budgets: Decision Training, Calibration, and Implicit Priors](https://arxiv.org/abs/2610.26325) · Prevalence shift. Compare class priors across datasets in WP6.
- [ ] R34 · [Decision Models for Financial NLP: A Benchmark of Jev and OpenAI's Decisions API](https://arxiv.org/abs/2611.38951) · Financial NLP. Choose relevant financial classification controls.
- [ ] R35 · [JevRisk: Zero-Shot Financial Risk Assessment with a Language Decision Model](https://arxiv.org/abs/2611.26999) · JevRisk. Check task mismatch before applying conclusions to transactions.
- [ ] J01 · Inspect the [independent Jev calibration audit](https://github.com/jujumilk3/jev-calibration-audit) and verify its version, datasets and reproducibility. Track as a code resource separately from papers.

## 2. Foundations and data

- [x] F01 · Python package, uv metadata, immutable schemas and shared Predictor contract.
- [x] F02 · Dataset loader and CSV validation. Synthetic dataset_1 has 1,000 train, 200 eval and 300 test rows. External dataset_2 has 300 test rows.
- [x] F03 · Five tests passed and the direction smoke run completed. [Evidence and limitations](PROGRESS.md).
- [x] F04 · Verify clean uv sync, imports, tests and Git status. Record environment versions.
- [ ] D01 · Agree a versioned taxonomy. Confirm whether the proposed 36 business categories apply. Define IDs, names, inclusions, exclusions, ambiguous cases and annotation review.
- [x] D02 · Load inline labels into a UUID mapping, validate coverage and keep labels out of model inputs. [Evidence](PROGRESS.md)
- [ ] D03 · Obtain Banking77 first and AG News as a cross-domain control. Record licenses, versions and hashes. Add a task-neutral text adapter without fabricated banking fields. Use business data only within approved scope.
- [ ] D04 · Produce split manifests. Reserve calibration from development data before tuning. Preserve chronology for banking data, deduplicate across splits, log class support and seal both test sets. Check that external labels map to the same taxonomy.
- [ ] D05 · Optional breadth after the main study. Add SST-2, DBpedia, CLINC150 and MASSIVE when they answer a specific transfer question.

## 3. Reproducible benchmark before optimization

- [ ] I01 · Implement separate LLM and Jev clients behind Predictor. Verify model IDs, supported inputs, class limits, example support, probability semantics, quotas and pricing. Test invalid labels, timeouts, retries and missing scores with mocks.
- [ ] I02 · Add immutable run directories and a deterministic request cache keyed by provider, model version, input hash, prompt, ordered labels, examples and parameters. Keep stochastic repetitions distinct. Test resume without duplicate calls. Replace the fixed output path in scripts/benchmark.py.
- [x] I03 · Store metadata, UUID predictions, optional scores, latency, tokens, cost and failures. Replay offline. [Evidence](PROGRESS.md)
- [x] I04 · Extend accuracy and macro-F1 with per-class precision, recall and F1, confusion matrices, uncertainty intervals, paired comparisons, p50/p95 latency, cost and invalid response rate. Predeclare primary metric, seeds, ties and error handling.
- [ ] I05 · Verify local M4 24 GB resources for embeddings, retrieval and classical training. Profile peak memory and throughput before any optional quantized model. Keep local inference optional.
- [ ] I06 · Dry-run budget and cache checks. Record calls, optimizer cost, retry allowance, tokens and a spend ceiling before any live batch.

### Baseline register

For each baseline save predictions and a comparable evaluation report on the same labeled rows. Reuse B04 and B07 for matching zero-shot controls.

- [x] B01 · TF-IDF + logistic regression on synthetic merchant categories. [Results and limitations](PROGRESS.md)
- [x] B02 · TF-IDF + LightGBM. [Results with seeds 42 and 43](PROGRESS.md)
- [ ] B03 · Frozen embeddings + logistic regression.
- [ ] B04 · LLM zero-shot.
- [ ] B05 · LLM fixed few-shot.
- [ ] B06 · LLM class log probabilities if supported. Validate multi-token labels.
- [ ] B07 · Jev zero-shot.
- [ ] B08 · Jev few-shot if supported.
- [ ] B09 · Local zero-shot NLI or quantized LLM if resources permit.
- [ ] B10 · Run [Tev SystemOne choices](configs/experiments/tev.toml) with both prompt releases on Ollama. Model download pending.
- [x] Named model configuration and versioned prompt registry. [Validation](PROGRESS.md)

### Metric verification

- [x] Classification, ranking, recall at four FPR caps, calibration, abstention, validity and latency on [B01 and B02](PROGRESS.md).
- [x] Seed variance on B02 and offline metric replay. [Definitions](configs/models/README.md)
- [ ] Measure prompt and model variance with matched live configurations.
- [ ] Verify billing, token counts, class probabilities and logprobs on the target gateway. Mock coverage only.
- [ ] Repeat low-FPR measurements with enough negatives to resolve 0.1% FPR.

## 4. Experiment register

P0 first, P1 after controls, P2 after component selection. Each ID denotes a comparison, potentially several runs. Fit on train, select on eval and never feed test errors to the optimizer. For each WP publish a comparison table, examples of changed errors and a keep/drop decision.

### WP1 · Prompt optimization · P0

Can automated edits beat the best manual prompt? Hold labels and demonstrations fixed. Use the same LLM optimizer for both targets. Report the two-by-two transfer matrix and search cost.

- [ ] E1.01 · Minimal prompt
- [ ] E1.02 · Detailed manual prompt
- [ ] E1.03 · Generate and rank 20-50 candidates
- [ ] E1.04 · OPRO
- [ ] E1.05 · ProTeGi
- [ ] E1.06 · GEPA
- [ ] E1.07 · MIPROv2
- [ ] E1.08 · TextGrad
- [ ] E1.09 · Transfer frozen LLM prompt to Jev
- [ ] E1.10 · Transfer frozen Jev prompt to LLM

### WP2 · Label descriptions · P0

Can definitions outperform prompt edits? Start with a confused pair such as groceries and restaurants. Freeze IDs, track both directions of confusion and compare against WP1 at equal cost.

- [ ] E2.01 · Bare names
- [ ] E2.02 · Short definitions
- [ ] E2.03 · Long definitions
- [ ] E2.04 · Positive examples
- [ ] E2.05 · Counterexamples
- [ ] E2.06 · Contrastive definitions for confused pairs
- [ ] E2.07 · GEPA label edits
- [ ] E2.08 · Joint question and definition edits
- [ ] E2.09 · Definition ensemble
- [ ] E2.10 · Input-dependent descriptions

### WP3 · Dynamic examples · P1

Does retrieval beat static examples? Index train only, exclude self-matches and duplicates. Sweep k = 0, 1, 3, 5, 10, 20 within context limits. Record selected UUIDs, order, token use and latency.

- [ ] E3.01 · Zero-shot control
- [ ] E3.02 · Random few-shot
- [ ] E3.03 · Stratified few-shot
- [ ] E3.04 · TF-IDF retrieval
- [ ] E3.05 · BM25
- [ ] E3.06 · Semantic retrieval
- [ ] E3.07 · Hybrid lexical and semantic retrieval
- [ ] E3.08 · MMR diversity sweep from 0 to 1
- [ ] E3.09 · Hard examples from out-of-fold errors
- [ ] E3.10 · Confusion-based positive and negative pairs
- [ ] E3.11 · Example count sweep
- [ ] E3.12 · Similarity, reverse and random order

### WP4 · Decision space · P0

Does pruning help Jev after counting excluded true labels? Compare end-to-end accuracy, recall@K, accuracy given inclusion, mean menu size and calls per row. Define ties and fallback before running.

- [ ] E4.01 · All classes
- [ ] E4.02 · One-vs-rest
- [ ] E4.03 · Pairwise decisions
- [ ] E4.04 · Manual hierarchy
- [ ] E4.05 · LLM-generated hierarchy
- [ ] E4.06 · Embedding top-K
- [ ] E4.07 · LightGBM top-K
- [ ] E4.08 · LLM top-K
- [ ] E4.09 · Confidence-adaptive K
- [ ] E4.10 · Iterative elimination
- [ ] E4.11 · Candidate tournament
- [ ] E4.12 · Aggregate multiple structures

### WP5 · Ensembles · P1

Does diversity justify extra calls? Measure disagreement and gain over the best single model. Align label IDs, define tie breaks and train stackers only on out-of-fold predictions or a dedicated holdout.

- [ ] E5.01 · LLM self-consistency
- [ ] E5.02 · LLM prompt ensemble
- [ ] E5.03 · Jev question ensemble
- [ ] E5.04 · Jev definition ensemble
- [ ] E5.05 · Decision structure ensemble
- [ ] E5.06 · LLM and Jev hard vote
- [ ] E5.07 · LLM and Jev soft vote with comparable scores
- [ ] E5.08 · ML, LLM and Jev fusion
- [ ] E5.09 · Class-specific voting weights
- [ ] E5.10 · Logistic stacking
- [ ] E5.11 · LightGBM stacking
- [ ] E5.12 · Optimize weights

### WP6 · Calibration and confidence · P0

Can a score predict correctness? Fit on reserved calibration data only. Compare reliability plots, ECE with fixed bins, Brier score and NLL when distributions exist. Check conformal coverage and set size separately.

- [ ] E6.01 · Raw score audit
- [ ] E6.02 · Class order perturbations
- [ ] E6.03 · Question paraphrases
- [ ] E6.04 · Contextual calibration
- [ ] E6.05 · Batch calibration
- [ ] E6.06 · Temperature scaling
- [ ] E6.07 · Platt scaling
- [ ] E6.08 · Isotonic regression
- [ ] E6.09 · Dirichlet calibration
- [ ] E6.10 · Per-class calibration
- [ ] E6.11 · Conformal prediction with independent calibration
- [ ] E6.12 · Correctness model from margins, entropy, disagreement and neighbor distances

### WP7 · Routing and policy · P1

Which policy maximizes coverage at a fixed quality and spend? Use held-out predictions for policy fitting. Compare with always using each endpoint. Count escalations, rejections and end-to-end p95 latency.

- [ ] E7.01 · Confidence threshold
- [ ] E7.02 · ML to Jev
- [ ] E7.03 · Jev to LLM
- [ ] E7.04 · LLM to Jev
- [ ] E7.05 · LightGBM router
- [ ] E7.06 · Class-specific routing
- [ ] E7.07 · F1 thresholds
- [ ] E7.08 · Recall at fixed FPR with positives and denominators specified
- [ ] E7.09 · Cost matrix
- [ ] E7.10 · Selective prediction and abstention
- [ ] E7.11 · Adaptive inference budget

### WP8 · Joint optimization · P2

- [ ] Freeze the shortlist from WP1-WP7. Record ten search dimensions: model, question, definitions, examples, decision structure, K, ensemble, calibration, threshold and routing.
- [ ] Compare Optuna numeric search, GEPA text search and a hybrid under the same tuning budget. Exclude unsupported combinations.
- [ ] Plot the Pareto frontier for quality, calibration, cost and latency. Remove one component at a time and compare with the best individual method.
- [ ] Freeze one to three finalists, exact configurations and stopping rules before opening test results.

## 5. Budget and delivery

Use the following six sprints as estimates. No calendar commitments. Reprioritize when quota or data constraints change.

| Weeks | Work | Exit evidence |
|---|---|---|
| 1-2 | Reading, API audit, taxonomy | Hypotheses, splits, cost ceiling |
| 3-4 | Baselines and WP1 | Paired zero-shot results and prompt transfer |
| 5-6 | WP2 and WP3 | Definition and retrieval ablations |
| 7-8 | WP4 and WP5 | Candidate coverage and ensemble costs |
| 9-10 | WP6 and WP7 | Calibration and risk-coverage curves |
| 11-12 | WP8 and final evaluation | Frozen runs, report and reproduction commands |

- [ ] Preselect on nested evaluation samples. Target 50 configurations × 100 rows, then 15 × 500, then 5 × 2,000. Cap at available unique rows. Dataset_1 has only 200 eval rows, so collapse redundant stages. Never borrow test rows.
- [ ] Estimate base calls as configurations × rows × repetitions × calls per prediction. Example: 20 × 500 × 1 × 1 = 10,000 calls. Add search calls and retries, subtract verified cache hits and use actual pricing.
- [ ] Evaluate frozen finalists and controls once per held-out split. Compare paired changes with 95% confidence intervals, note multiple comparisons and report external shift separately.
- [ ] Assess exploratory targets against a named baseline: +3 to +10 accuracy points, higher macro-F1 and minority recall, 30% relative ECE reduction, lower prompt variance, 30-50% lower cost at matched quality, higher coverage at fixed accuracy and transfer across datasets. Report misses explicitly.
- [ ] Publish a reproducible internal report with data provenance, environment, commands, run IDs, limitations and recommendations for LLM versus Jev.

## 6. Handoff template

Append one entry per milestone to PROGRESS.md. Link the entry beside completed items above.

| Date / ID | Hypothesis and control | Data hash / split | Model, code, seed, config | Run path / note | Metric delta and interval | Calls / cost | Decision and next step |
|---|---|---|---|---|---|---|---|
| YYYY-MM-DD / E… | | | | | | | |
