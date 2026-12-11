"""Exact reference-feature coverage at a fixed four-shot budget.

Distances describe coverage of the original normal reference bank, not semantic
importance or test performance. All vectors, categories and prescribed seeds are
included. Results resume at category/seed boundaries.
"""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.features import Features
from industrial_ad.methods import DinoDetector
from industrial_ad.official import limit_cpu_threads
from industrial_ad.protocol import CATEGORIES, SEEDS, save_json


def coverage(full, index, batch=1024):
    chunks = []
    for start in range(0, len(full), batch):
        d, _ = index.search(full[start : start + batch], 1)
        chunks.append(np.maximum(d[:, 0] / 2, 0))
    d = np.concatenate(chunks)
    return {
        "mean_distance": float(d.mean()),
        "p95_distance": float(np.quantile(d, 0.95)),
        "max_distance": float(d.max()),
        "vectors": len(d),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    p.add_argument("--device", default="mps")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--include-coreset", action="store_true")
    a = p.parse_args()
    limit_cpu_threads(1)
    results, root = Path(a.results), Path(a.data_root)
    manifest = json.loads((results / "manifest.json").read_text())
    out = results / "analysis/coverage"
    out.mkdir(parents=True, exist_ok=True)
    features = Features(a.device, cache_only=a.cache_only)
    methods = ["medoid25", "random25", "medoid50"]
    if a.include_coreset:
        methods.append("coreset25")
    for category in CATEGORIES:
        for seed in SEEDS:
            target = out / f"{category}_seed{seed}.json"
            rows = json.loads(target.read_text()) if target.exists() else []
            done = {row["method"] for row in rows}
            missing = [method for method in methods if method not in done]
            if not missing:
                continue
            refs = [
                root / q
                for q in manifest["categories"][category]["references"][f"4/{seed}"]
            ]
            full = DinoDetector(features, refs, "official", seed)
            for method in missing:
                started = time.perf_counter()
                small = DinoDetector(features, refs, method, seed)
                row = {
                    "category": category,
                    "shot": 4,
                    "seed": seed,
                    "method": method,
                    "full_vectors": len(full.bank),
                    "retained_vectors": len(small.bank),
                    "retention": len(small.bank) / len(full.bank),
                    **coverage(full.bank, small.index),
                }
                row["analysis_seconds"] = time.perf_counter() - started
                rows.append(row)
                print(row, flush=True)
                del small
            save_json(target, rows)
            del full
    all_rows = [r for q in out.glob("*.json") for r in json.loads(q.read_text())]
    expected = {
        (category, seed, method)
        for category in CATEGORIES
        for seed in SEEDS
        for method in methods
    }
    present = {(row["category"], row["seed"], row["method"]) for row in all_rows}
    pd.DataFrame(all_rows).to_csv(out.parent / "coverage.csv", index=False)
    save_json(
        out.parent / "coverage_status.json",
        {
            "complete": expected <= present,
            "comparisons": len(all_rows),
            "metric": "nearest retained reference cosine distance for every original reference descriptor",
            "includes_retained_vectors": True,
            "aggregation": "mean, p95 and maximum per bank; category and seed means in report",
            "limitations": "reference-bank geometric coverage does not establish defect sensitivity or semantic rarity",
        },
    )


if __name__ == "__main__":
    main()
