# QubitTune — Quantum-Inspired Hyperparameter Optimization for Deep Learning Models

QubitTune is planned as a reusable, model-aware hyperparameter-optimization framework. A registered model adapter supplies an architecture and conditional search space for each dataset/task. The proposed method couples a **classical quantum-inspired evolutionary algorithm (QIEA)** with staged candidate training: promising configurations receive larger training budgets while total compute is tracked. The research target compares it with established search methods across MLP/CNN workloads on MNIST, Fashion-MNIST, and CIFAR-10. The current code is the first MNIST/small-CNN prototype, not the complete framework. It makes no quantum advantage claim.

## 1. Create the environment (Windows PowerShell)

Open PowerShell and move to this folder, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that PowerShell window, then activate again. This setting lasts only for that window.

## 2. Confirm PyTorch and GPU

```powershell
python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

This uses the official PyTorch CUDA 13.0 wheels; the computer reports an NVIDIA driver that supports CUDA 13.1. If the GPU check still fails, we can switch to the wheel selected by PyTorch's official installer. The project's small CNN can also run on CPU if needed.

## 3. Train the first baseline

After installing the packages and confirming PyTorch, run:

```powershell
python -m qubittune.train_baseline --epochs 3 --seed 42
```

MNIST downloads the first time. The script reports training loss and validation accuracy, then saves `results/baseline_best.pt` and `results/baseline.json`. It deliberately does not score the held-out test set during tuning.

## Show the result in the local dashboard

Install the dashboard dependency, then start the app:

```powershell
python -m pip install streamlit
python -m streamlit run app.py
```

Streamlit opens a local webpage with buttons to train the baseline and run the initial QIEA and Random Search prototypes, plus their validation summaries, candidate settings, and saved run times.

## Initial QIEA prototype

The prototype uses 13 binary decisions to encode learning rate, batch size, optimizer, and dropout. Q-bit angles define classical probabilities for observing 0/1; the loop evaluates each decoded CNN candidate and rotates probabilities toward the best observed candidate.

From the terminal, run:

```powershell
python -m qubittune.run_qea --population 4 --generations 3 --epochs 1 --max-train-samples 5000 --max-validation-samples 1000 --seed 42
```

The dashboard also has a **Run QIEA prototype** button. This initial 12-evaluation run uses a fixed 5,000-example training subset and 1,000-example validation subset to keep the demo practical. Its accuracy is a development score and must not be compared directly with the full-split baseline. Results are saved in `results/qea_history.json` and `results/qea_best_config.json`.

## Current prototype and target scope

- **Implemented workload:** MNIST with one small CNN and a fixed 50,000 train / 10,000 validation split from the official training set; the official 10,000-image test set is reserved.
- **Implemented search space:** learning rate, batch size, optimizer, and dropout, encoded in 13 bits.
- **Implemented prototype runs:** a three-epoch full-split baseline, plus one 12-evaluation QIEA run and one 12-evaluation Random Search run on the same small training/validation subset.
- **Target workloads:** MNIST with an MLP and compact CNN, Fashion-MNIST with a compact CNN, and CIFAR-10 with a small CNN. These are separate controlled tasks, not a claim that one architecture suits every application.
- **Target model-specific search:** shared training parameters plus architecture settings such as MLP hidden depth/width or CNN depth/channel width.
- **Target comparisons:** QIEA, Random Search, a feasible Grid Search, and TPE; repeated seeds and quality-versus-compute reporting.
- **Proposed resource-aware method:** staged candidate training integrated with QIEA; Hyperband is a relevant comparator. The scheduler is not implemented yet.
- **Planned extensions:** a FastAPI service and algorithm ablations after the core model-aware comparison is working.

The current prototype is a feasibility milestone. Cross-model and cross-dataset results, repeated-seed comparisons, and final held-out test evaluation remain future work.
