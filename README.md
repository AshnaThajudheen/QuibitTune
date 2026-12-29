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

## 3. Run

```
python -m pytest
python -m streamlit run app.py
python -m qubittune.experiment --seeds 1 2 3 4 5 --generations 10 --final-epochs 5
```

Workloads: mnist-mlp, mnist-cnn, fashion-cnn, cifar10-cnn. Methods: qea, qea_staged, random, tpe.
Results are saved in results/runs. Not implemented: Grid Search and Hyperband.
