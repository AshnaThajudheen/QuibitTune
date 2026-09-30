# QubitTune — model-aware quantum-inspired hyperparameter optimization

## Approved project title

**Quantum-Inspired Hyperparameter Optimization for Deep Learning Models**

Keep this wording as the formal title submitted for approval. A useful research subtitle is **A controlled evaluation across deep-learning architectures and image-classification benchmarks**.

## What the project is

QubitTune is a reusable hyperparameter-optimization framework. It accepts a registered dataset, a model-building function, and that workload's valid search space; it then uses a classical Quantum-Inspired Evolutionary Algorithm (QIEA) to propose configurations, trains/evaluates each candidate, and returns the selected model configuration and experiment record.

The research is **not** “build one CNN for MNIST.” MNIST and CIFAR-10 are benchmark workloads for evaluating whether the search method works across different data difficulty and model architectures. The first research scope is image classification. The framework design can accept other model families later, but the project should not promise NLP, clinical, or arbitrary application support without implementing and evaluating them.

The QIEA runs on ordinary CPU/GPU hardware. Q-bit angles are classical probabilities used to sample configurations; no quantum computer or quantum advantage is claimed.

## Stronger research direction

The technical focus should be **model-aware, budget-constrained QI-HPO**, not a dashboard that runs one fixed CNN. QubitTune will use conditional search spaces for different model adapters and investigate staged candidate evaluation: screen many configurations cheaply, then allocate more epochs/data to candidates that perform well at the same screening stage. QIEA proposes the configurations; a fidelity scheduler manages training resources.

This is a proposed design, not a verified novelty claim. Prior work already applies QIEA to neural architecture search and uses early stopping on CIFAR-10, so “QIEA + CNN architecture search” or “QIEA + early stopping” alone is not a defensible novelty claim. The focused literature review must determine whether the proposed conditional, budget-controlled setup adds a distinct contribution. [Q-NAS, Applied Soft Computing](https://doi.org/10.1016/j.asoc.2022.108674), [QIEA CNN architecture search, IEEE CEC](https://doi.org/10.1109/CEC48606.2020.9185727).

> Across different model–dataset workloads, can a model-aware QIEA with staged resource allocation find competitive configurations within a fixed GPU-time budget, compared with Random Search, Grid Search, TPE, and Hyperband?

The main evidence will be quality-versus-compute curves and repeated runs across workloads. Improvement is a hypothesis to test, not a promised result.

## Workload plan

Each row is a separate controlled search problem. Compare optimizers **within the same row** so that a harder dataset or larger model does not distort the optimizer comparison.

| Workload | Dataset | Model adapter | Role |
|---|---|---|---|
| A | MNIST | MLP | Fast architecture-diversity benchmark |
| B | MNIST | Compact CNN / LeNet-style CNN | Existing prototype, then architecture-aware tuning |
| C | Fashion-MNIST | Compact CNN | More visually varied grayscale classification |
| D | CIFAR-10 | Small CNN; optionally a compact residual model if time permits | Color-image and higher-complexity benchmark |

The first release of the project should complete A–D with lightweight models. Larger architectures are an extension after run costs are measured on the available RTX 3050 6 GB laptop GPU. The current implementation supports only workload B on MNIST; the other rows are planned work.

## Model-aware search space

Use a common training configuration where possible, then add architecture-specific fields through each model adapter. This lets one optimizer handle different models without generating invalid settings.

| Shared training choices | Model-specific architecture choices |
|---|---|
| Log-scaled learning rate, batch size, optimizer, dropout, weight decay | MLP: hidden depth and width. CNN: convolutional depth and channel width; optional kernel-size choice. |

The adapter validates and decodes a candidate for its workload. Inactive or invalid fields are masked or omitted. Keep the architecture and data pipeline fixed within each optimizer comparison; tune model depth/width in the specified architecture-search runs. Fix training epochs in the initial controlled comparison. Treat epochs as a fidelity/resource setting only in the later multi-fidelity extension.

## QIEA research design

1. Encode discrete, integer, categorical, and log-scaled continuous settings into a documented conditional candidate representation.
2. Initialize classical probability angles and observe candidate model/configuration pairs.
3. Train all candidates at a low, equal fidelity; compare candidates only within the same fidelity rung.
4. Promote a predeclared fraction of promising candidates to higher data/epoch budgets, while accounting for cumulative GPU time.
5. Update the QIEA from evaluated candidates and keep every proposed/promoted/pruned trial in the run history.
6. Stop at a declared total resource budget; select the best candidate at the agreed final fidelity.
7. Retrain the selected configuration under a predeclared final-training protocol and evaluate the held-out test set once.

The current code has a first fixed-step QIEA rotation loop. A later ablation may investigate adaptive rotation or diversity monitoring, but the first research contribution should be the integrated model-aware search and controlled resource allocation. Exact fidelity rungs should be selected after measuring workload costs. Literature review must establish whether any component is novel; do not describe it as novel before that review.

## Comparison protocol

- Methods: QIEA with the proposed fidelity scheduler, Random Search, Optuna TPE, and Hyperband; use a small-budget Grid Search where a coarse grid is feasible.
- Compare methods separately on each workload, using the same split, search domain, candidate training fidelity, and declared budget.
- Track both completed evaluations and cumulative GPU training time. Equal trial counts alone can hide different training costs.
- Repeat with multiple optimizer seeds; report mean and variability, not only the best single run.
- Primary measure: best validation accuracy versus cumulative compute. Also report macro-F1, validation loss, wall-clock/GPU time, and number of evaluations where applicable.
- Keep test data out of candidate selection. Report final test metrics only after fixing the search protocol and selecting the configuration.
- Include standard CNN/MLP configurations as reference baselines. Do not compare a full-data baseline score directly with a smaller-subset search score.

## Software modules

1. **Frontend and experiment dashboard** — configure workloads and methods; view progress, candidate history, and comparison charts. Current UI: Streamlit.
2. **Experiment orchestration and budget control** — validate requests, start runs, apply budgets, and expose status/results. Current orchestration is local Python; a FastAPI service is a planned architectural upgrade.
3. **Dataset and reproducibility registry** — load MNIST, Fashion-MNIST, and CIFAR-10; normalize, split deterministically, and reserve test data.
4. **Model adapter library** — common interface for MLP/CNN builders and workload-specific search-space constraints.
5. **Candidate trainer and evaluator** — train one candidate, score validation data, measure time, and manage checkpoints.
6. **Optimizer and comparator engine** — common interface for QIEA, Random, Grid, and TPE; save comparable trial records.
7. **Experiment store and reporting** — save run metadata and histories; produce convergence, quality-versus-compute, and final test reports.

## Current evidence and limits

- MNIST preprocessing and a fixed 50,000/10,000 train/validation split from the official training set are implemented; the official 10,000-image test set is held aside.
- A small CNN baseline reached **98.73% validation accuracy** after three epochs on the full split. This is not a test score.
- An initial 12-candidate QIEA run and 12-candidate Random Search run completed on 5,000 training / 1,000 validation examples, one epoch per candidate, seed 42. Their best validation scores were **92.30%** and **93.10%**, respectively. This single small pilot does not establish which method is better and cannot be compared directly to the full-split baseline.
- The current 13-bit search space tunes learning rate, batch size, optimizer, and dropout for one MNIST CNN. It does not yet tune model depth or support the other workload rows.
- CIFAR-10, Fashion-MNIST, MLP/model adapters, architecture search, Grid/TPE comparisons, repeated-seed analysis, adaptive QIEA ablation, and final held-out test reporting remain to be built.

## One-year sequence

| Stage | Work | Exit evidence |
|---|---|---|
| 1. Reproducible prototype | Environment, data split, baseline, current QIEA and Random pilot | Re-run logs and reproducible MNIST results |
| 2. Model-aware framework | Dataset registry, common trainer, MLP/CNN adapters, conditional search spaces | Same optimizer API runs on more than one workload |
| 3. Optimizer suite | QIEA, Random, constrained Grid, TPE; implement fidelity rungs and budget accounting | Matched-protocol runs on MNIST workloads |
| 4. Cross-dataset experiments | Fashion-MNIST and CIFAR-10 workloads; repeat optimizer seeds | Quality-versus-compute curves and variability summaries |
| 5. QIEA study | Ablate fidelity scheduling and, if justified, adaptive updates | Evidence for or against each proposed component |
| 6. Finalization | Final model selection, held-out test evaluation, dashboard, report and viva | Reproducible package and defensible conclusions |

The current build is Stage 1. A 50% review should show the working prototype and a concrete Stage 2–6 plan; it should not present later stages as already completed.
