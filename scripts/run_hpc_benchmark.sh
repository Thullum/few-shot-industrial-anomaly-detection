#!/bin/bash
# Submit through HPC1 jsub; do not run on the login node.
set -euo pipefail
# The scheduler may assign a different HOME to the compute node. Pass the
# Phase I home explicitly, or use the directory where this launcher was uploaded.
phase_one_home="${1:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)}"
benchmark_python="$phase_one_home/.conda/envs/aiaa3201-benchmark/bin/python"
if [[ ! -x "$benchmark_python" ]]; then
    printf 'Benchmark Python is unavailable at %s\n' "$benchmark_python" >&2
    exit 1
fi
cd "$phase_one_home/aiaa3201_gpu_benchmark"
mkdir -p results/main/benchmarks
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$benchmark_python" - <<'PY'
import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import torch

assert torch.cuda.is_available(), "CUDA is not available on this allocated node."
assert torch.cuda.device_count() == 1, (
    "Expected one scheduler-visible GPU. Ask HPC support about GPU binding; "
    "do not select a different physical GPU manually."
)
info = {
    "hostname": platform.node(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "utc_start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "nvidia_smi": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        text=True,
    ),
}
Path("results/main/benchmarks/hpc_environment.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info, indent=2), flush=True)
PY
"$benchmark_python" -m pip freeze > results/main/benchmarks/hpc_packages.txt
timeout 30m "$benchmark_python" -u scripts/benchmark.py --results results/main --device cuda:0 --images 20
"$benchmark_python" - <<'PY'
import json
from pathlib import Path
from industrial_ad.readiness import exact_cuda_benchmark

folder = Path("results/main/benchmarks")
path = folder / "cuda_0.json"
payload = json.loads(path.read_text())
payload["hardware"] = json.loads((folder / "hpc_environment.json").read_text())
path.write_text(json.dumps(payload, indent=2) + "\n")
assert exact_cuda_benchmark(Path("results/main")) is not None, "Incomplete CUDA benchmark."
print("BENCHMARK COMPLETE: 18 matched category/method records saved to " + str(path), flush=True)
PY
