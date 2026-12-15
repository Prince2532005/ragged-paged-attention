#!/usr/bin/env bash
# Local Linux / WSL2 benchmark. Run from an extracted copy on a Linux filesystem.
set -euo pipefail
cd -- "$(dirname -- "$0")"
unset TRITON_INTERPRET PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi --query-gpu=name,driver_version --format=csv; then
    echo "No NVIDIA GPU visible. Check the NVIDIA driver and WSL2 GPU access." >&2
    exit 1
fi
if ! command -v python3.12 >/dev/null; then
    echo "Install Python 3.12 with its venv module in Ubuntu first." >&2
    exit 1
fi
if [[ ! -x .venv-gpu/bin/python ]]; then
    python3.12 -m venv .venv-gpu
fi
py=.venv-gpu/bin/python
"$py" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
"$py" -m pip install triton==3.6.0 numpy==2.4.2 pytest==9.0.2
"$py" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Check the host driver and restart the Linux session.")
print("Benchmark device", torch.cuda.get_device_name())
PY
"$py" -m pytest tests/test_ragged.py -q -k test_triton_against_sdpa
result="ragged_gpu_$(date -u +%Y%m%d_%H%M%S).json"
"$py" -m bench.bench_ragged --cuda --output "$result" >/dev/null
"$py" - "$result" <<'PY'
import json
import sys
from pathlib import Path
run = json.loads(Path(sys.argv[1]).read_text())
print("Workload     Fixed (us)    Packed (us)    Fixed / packed")
for name, work in run["workloads"].items():
    gpu = work["cuda"]
    t = gpu["median_decode_us"]
    print(f"{name:<12} {t['fixed']:10.2f} {t['packed']:14.2f} {gpu['fixed_over_packed']:15.3f}x")
print("Saved", sys.argv[1])
PY
