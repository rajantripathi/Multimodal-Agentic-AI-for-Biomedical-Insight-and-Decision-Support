#!/usr/bin/env bash
set -euo pipefail

if [[ "${EUID}" -eq 0 ]]; then
  echo "Run as non-root user with sudo privileges."
  exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git tmux build-essential

python3 -m venv venv
source venv/bin/activate

venv/bin/pip install --upgrade pip wheel setuptools
venv/bin/pip install -r requirements.txt

# Install GPU extras after CUDA-matched torch installation.
venv/bin/pip install -r requirements-gpu.txt

mkdir -p data/raw data/processed /mnt/models/hf_cache /mnt/models/torch_cache

echo "Bootstrap complete. Next: install CUDA-matched torch/torchvision and run scripts/check_gpu.py"
