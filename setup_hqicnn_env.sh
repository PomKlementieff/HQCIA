#!/usr/bin/env bash
# One-time environment for the HQICNN external baseline (needs Python >= 3.10; the TF 2.7 env is 3.8).
# Uses conda if available, otherwise a venv from python3.10/3.11 if installed.
set -e
if command -v conda >/dev/null 2>&1; then
  conda create -y -n hqicnn python=3.11
  eval "$(conda shell.bash hook)"; conda activate hqicnn
else
  PY=$(command -v python3.11 || command -v python3.10 || true)
  [ -z "$PY" ] && { echo "Need conda or python3.10+/3.11 (sudo apt install python3.11 python3.11-venv)"; exit 1; }
  $PY -m venv ~/hqicnn_env && source ~/hqicnn_env/bin/activate
fi
pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install pennylane==0.40 scikit-learn
python -c "import torch, pennylane as qml; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| pennylane', qml.__version__)"
