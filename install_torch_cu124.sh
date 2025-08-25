#!/usr/bin/env bash
set -euo pipefail

# CUDA 12.4 wheel install for PyTorch (works well on Runpod PyTorch 2.4.0 template)
# Usage:
#   bash install_torch_cu124.sh

python -V
python -m pip install -U pip setuptools wheel

# Install PyTorch + CUDA 12.4 wheels
pip install --index-url https://download.pytorch.org/whl/cu124   "torch==2.4.1+cu124" "torchvision==0.19.1+cu124" "torchaudio==2.4.1+cu124"

# Quick sanity check
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda_is_available:", torch.cuda.is_available())
print("device_count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("name[0]:", torch.cuda.get_device_name(0))
PY
