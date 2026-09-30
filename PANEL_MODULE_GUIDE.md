# QubitTune — panel guide and module status

## Formal title

**Quantum-Inspired Hyperparameter Optimization for Deep Learning Models**

Keep the approved title. Describe the research focus as a reusable, model-aware HPO framework evaluated across different model–dataset workloads.

## What the project is

QubitTune is not an MNIST classifier project. It is a model-aware framework for searching architecture and training configurations across supported deep-learning tasks. Its proposed technical focus is to combine conditional search spaces with staged candidate evaluation: many candidates receive a small training budget, and promising candidates receive more resources. The QIEA proposes candidates; the scheduler controls training fidelity and total budget.

The first experiment suite should cover MNIST with an MLP and a compact CNN, Fashion-MNIST with a compact CNN, and CIFAR-10 with a small CNN. Each optimizer is compared within each workload under the same data split and total compute budget. Broader modalities such as NLP and medical imaging are outside the current validated scope.

This is a research direction to validate, not a novelty claim yet. QIEA-based neural architecture search and early stopping on CIFAR-10 have prior work; the literature review must distinguish QubitTune's exact model-aware search/resource-allocation protocol from that work. [Q-NAS, Applied Soft Computing](https://doi.org/10.1016/j.asoc.2022.108674), [QIEA CNN architecture search, IEEE CEC](https://doi.org/10.1109/CEC48606.2020.9185727).

## Seven software modules

| Module | Purpose | Current state |
|---|---|---|
| **1. Frontend and experiment dashboard** | Select a workload and optimizer; inspect runs, trial history, and quality-versus-compute curves. | Streamlit app displays the MNIST CNN baseline and initial QIEA/Random runs. |
| **2. Experiment orchestration and budget control** | Validate run settings, launch work, enforce total compute limits, manage fidelity promotions, and return status. | Local Python orchestration works. Fidelity scheduling and a separate FastAPI service are planned, not implemented. |
| **3. Dataset and reproducibility registry** | Load datasets, normalize, make seeded splits, and keep test data held out. | MNIST only; fixed 50,000/10,000 train/validation split. Official 10,000-image test set is reserved. |
| **4. Model adapter library** | Provide a common model interface and workload-specific search-space constraints. | One small CNN is implemented. MLP, Fashion-MNIST, CIFAR-10, and architecture-aware settings are planned. |
| **5. Candidate trainer and evaluator** | Train each model candidate; return validation score and resource measurements. | Initial MNIST candidate evaluator exists; short one-epoch subset evaluation only. |
| **6. Optimizer and comparator engine** | Run QIEA with staged fidelity alongside Random, Grid, TPE, and Hyperband comparators. | Initial single-fidelity QIEA and Random runs exist. Fidelity scheduling, Grid/TPE/Hyperband, and repeated-seed comparisons are not implemented. |
| **7. Experiment store and reporting** | Save configs, seeds, scores and timing; summarize curves and final test results. | JSON histories and dashboard summaries exist. Cross-workload statistics and final test reports are planned. |

## Evidence completed so far

- **MNIST CNN baseline:** 98.73% validation accuracy after three epochs on the 50,000/10,000 split; recorded training time 106.24 seconds. It is a validation result, not a test result.
- **Initial QIEA pilot:** 12 candidate evaluations; 5,000 training and 1,000 validation examples per candidate; one epoch each; best validation accuracy 92.30%; elapsed run time 33.81 seconds.
- **Initial Random Search pilot:** same 12-evaluation/small-subset setup; best validation accuracy 93.10%; elapsed run time 37.72 seconds.
- The QIEA and Random Search runs are a useful pilot comparison, not conclusive evidence: one seed and a small budget are insufficient to infer a reliable winner. Their scores must not be compared with the full-split baseline.

## Suggested panel answers

**“What is the project?”**

> QubitTune is a model-aware framework for deep-learning optimization. Its proposed method uses a classical QIEA to generate model-specific architecture and training configurations, then stages training so that promising candidates receive more resources. We plan to compare it with Random Search, Grid Search, TPE, and Hyperband across MLP/CNN workloads on MNIST, Fashion-MNIST, and CIFAR-10 under matched compute budgets. It uses classical hardware; no quantum advantage is claimed.

**“Why more than one model?”**

> Hyperparameters and useful architectures depend on the task. An MLP and a CNN do not share exactly the same architecture settings, so QubitTune uses model adapters and conditional search spaces. We compare optimizer methods within each model–dataset workload to separate optimizer effects from model and dataset difficulty.

**“Is the project 50% complete?”**

> We have a working first prototype: the MNIST data pipeline, a CNN baseline, the initial QIEA and Random Search pilots, and a dashboard. The cross-model and cross-dataset evaluation is still planned. For this review, we are presenting the completed prototype and the next milestones; we are not claiming the final research comparisons are complete.

**“Has QIEA beaten Random Search?”**

> Not in this one small pilot. Random Search reached 93.10% and QIEA 92.30% on the same reduced data and evaluation setup. One seed and 12 evaluations are not enough to decide which method is better, so we will repeat the comparison under larger, matched budgets across the planned workloads.

**“What is quantum-inspired here?”**

> Candidate hyperparameters are sampled from classical probabilities represented with Q-bit angles. The QIEA update changes those probabilities based on evaluated candidates. It runs with standard classical computation; no quantum processor is used.

## Next milestones

1. Implement the common workload/model interface and add an MLP adapter.
2. Add Fashion-MNIST and CIFAR-10 data adapters with fixed reproducible splits.
3. Expand and document shared and architecture-specific search spaces, including network depth/width.
4. Use a common budget-aware candidate record for QIEA, Random, Grid, and TPE.
5. Repeat experiments across seeds; report quality-versus-compute and variability per workload.
6. Evaluate the selected configuration on the held-out test set only after the search protocol is fixed.
7. Implement and evaluate staged training-budget allocation; label it planned until implemented and measured.
