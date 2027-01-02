# QubitTune — Quantum-Inspired Hyperparameter Optimization for Deep Learning Models

QubitTune is planned as a reusable, model-aware hyperparameter-optimization framework. A registered model adapter supplies an architecture and conditional search space for each dataset/task. The proposed method couples a **classical quantum-inspired evolutionary algorithm (QIEA)** with staged candidate training: promising configurations receive larger training budgets while total compute is tracked. It compares QIEA with Random Search, Grid Search and TPE on image, network-attack, brain MRI, knowledge-graph and uploaded CSV data. It makes no quantum advantage claim.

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

## 3. Run

```powershell
python -m pytest
python website/server.py
```

Then open http://127.0.0.1:5000 in a browser. The older Streamlit page still works: `python -m streamlit run app.py`.

From the command line:

```powershell
python -m qubittune.experiment --workloads mnist-cnn --methods qea random tpe grid --seeds 1 2 3 --final-epochs 5
python summarize.py
```

A search that is already saved is skipped, so after a crash run the same command again.

| Workload | Data | Model | Score |
|---|---|---|---|
| mnist-mlp, mnist-cnn, fashion-cnn, cifar10-cnn | downloads by itself | MLP or CNN | accuracy |
| unsw-mlp, unsw-lstm | `data/UNSW-NB15` (two CSV files) | MLP, 1D-CNN + LSTM | macro-F1 |
| mri-cnn, mri-resnet | `data/BRAIN_TUMOR_MRI` (Training, Testing) | CNN, ResNet-18 | macro-F1 |
| conceptnet-kg | `data/conceptnet`, made by `prepare_conceptnet.py` | DistMult, ComplEx, TransE, RotatE | MRR |
| custom-csv | upload it on the website | MLP | macro-F1 |

| Method | What it is |
|---|---|
| qea | QIEA, the proposed method |
| random, tpe, grid | baselines |
| qea_halving, random_halving | with Successive Halving |
| qea_adaptive, qea_own | QIEA variants for the ablation study |

Prepare ConceptNet once:

```powershell
python prepare_conceptnet.py conceptnet-assertions-5.7.0.csv.gz data/conceptnet
```

Searches are saved in `results/runs`, winning models in `models`, report tables and graphs in `results/report`.
The older separate UNSW-NB15 and MRI study is in `baselines.py` and `results/baseline`.
