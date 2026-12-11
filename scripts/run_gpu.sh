#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
results=results/reproduction-cuda
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU not visible"; print(torch.cuda.get_device_name())'
python scripts/bootstrap_sources.py
python -m pytest -q
python scripts/prepare.py
python -m industrial_ad.run --device cuda:0 --output "$results" --benchmark-images 0 \
  --methods template official medoid25 template_raw
python -m industrial_ad.run --device cuda:0 --output "$results" --benchmark-images 0 \
  --shots 4 --methods random25 medoid50 tile25 --cache-only
python -m industrial_ad.run --device cuda:0 --output "$results" --benchmark-images 0 \
  --methods coreset25 --cache-only
python scripts/benchmark.py --results "$results" --device cuda:0 --images 20 --update-results
python -m industrial_ad.summarize --output "$results"
python scripts/analyze_errors.py --results "$results"
python scripts/compare_rgb_pooling.py --results "$results"
python scripts/analyze_coverage.py --results "$results" --device cuda:0 --include-coreset --cache-only
python scripts/make_visuals.py --results "$results" --output-dir "$results/figures" --report-cases
