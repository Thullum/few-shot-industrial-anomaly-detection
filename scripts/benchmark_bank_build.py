"""Compare four-shot bank construction with reference features already cached."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.features import Features
from industrial_ad.methods import make_detector
from industrial_ad.official import limit_cpu_threads
from industrial_ad.protocol import CATEGORIES, SEEDS, save_json

METHODS = ("official", "medoid25", "coreset25")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/main")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/VisA_pytorch/1cls")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    limit_cpu_threads(1)
    manifest = json.loads((args.results / "manifest.json").read_text())
    features = Features("cpu", cache_only=True)
    records = []
    for category in CATEGORIES:
        for seed in SEEDS:
            group = manifest["categories"][category]["references"][f"4/{seed}"]
            references = [args.data_root / path for path in group]
            # Warm the file cache and check that all reference features exist.
            for method in METHODS:
                make_detector(features, references, method, seed)
            samples = {method: [] for method in METHODS}
            for offset in range(len(METHODS)):
                for method in METHODS[offset:] + METHODS[:offset]:
                    start = perf_counter()
                    detector = make_detector(features, references, method, seed)
                    samples[method].append(perf_counter() - start)
                    del detector
            records.extend(
                {
                    "category": category,
                    "seed": seed,
                    "method": method,
                    "seconds": seconds,
                    "median_seconds": median(seconds),
                }
                for method, seconds in samples.items()
            )
    save_json(
        args.output or args.results / "benchmarks/bank_build.json",
        {
            "shot": 4,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cpu_threads": torch.get_num_threads(),
            "includes": "reference decoding, rotations, cache reads, bank selection and FAISS indexing",
            "excludes": "model loading, feature extraction, threshold calibration and query inference",
            "summary_seconds": {
                method: median(r["median_seconds"] for r in records if r["method"] == method)
                for method in METHODS
            },
            "records": records,
        },
    )


if __name__ == "__main__":
    main()
