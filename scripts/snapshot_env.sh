#!/usr/bin/env bash
set -euo pipefail

source venv/bin/activate
venv/bin/pip freeze > requirements.lock.txt

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi > data/processed/nvidia_smi.txt
fi

python - <<'PY'
import json
try:
    import torch
    payload = {
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(torch.version.cuda),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
except Exception as exc:
    payload = {"error": str(exc)}

with open("data/processed/runtime_env.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
print("wrote environment snapshots")
PY
