"""Compare two image scores from the same four-shot RGB difference maps."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.features import Features
from industrial_ad.methods import TemplateDetector, read_rgb
from industrial_ad.metrics import threshold95
from industrial_ad.official import limit_cpu_threads
from industrial_ad.protocol import CATEGORIES, SEEDS


def strongest_window(anomaly):
    # Top-left anchor and the slice restrict the maximum to fully observed windows.
    means = cv2.boxFilter(anomaly, cv2.CV_64F, (14, 14), anchor=(0, 0))
    return float(means[:-13, :-13].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/main"))
    parser.add_argument(
        "--data-root", type=Path, default=Path("data/VisA_pytorch/1cls")
    )
    args = parser.parse_args()
    limit_cpu_threads(1)
    extractor = Features("cpu")
    manifest = json.loads((args.results / "manifest.json").read_text())
    decisions, calibration, metrics = [], [], []
    for category in CATEGORIES:
        spec = manifest["categories"][category]
        for seed in SEEDS:
            run = args.results / category / "4shot" / f"seed{seed}" / "template"
            refs = spec["references"][f"4/{seed}"]
            detector = TemplateDetector(extractor, [args.data_root / p for p in refs])
            original = json.loads((run / "calibration.json").read_text())
            assert original["files"] == spec["calibration"]
            scores = []
            for file, saved_score in zip(
                original["files"], original["scores"], strict=True
            ):
                score, anomaly = detector.predict(read_rgb(args.data_root / file))
                np.testing.assert_allclose(score, saved_score, rtol=1e-5, atol=1e-6)
                window = strongest_window(anomaly)
                scores.append(window)
                calibration.append((category, seed, file, saved_score, window))
            threshold = threshold95(scores)
            predictions = json.loads((run / "predictions.json").read_text())
            assert [p["file"] for p in predictions] == spec["test"]
            rows = []
            for p in predictions:
                window = strongest_window(np.load(run / p["map"]))
                area = 0.0
                if p["label"]:
                    mask = cv2.imread(str(args.data_root / spec["masks"][p["file"]]), 0)
                    if mask is None:
                        raise FileNotFoundError(spec["masks"][p["file"]])
                    area = float((mask > 0).mean())
                rows.append(
                    (
                        category,
                        seed,
                        p["file"],
                        p["label"],
                        area,
                        p["score"],
                        p["threshold"],
                        window,
                        threshold,
                    )
                )
            frame = pd.DataFrame(
                rows,
                columns=[
                    "category",
                    "seed",
                    "file",
                    "label",
                    "defect_fraction",
                    "original_score",
                    "original_threshold",
                    "window_score",
                    "window_threshold",
                ],
            )
            decisions.append(frame)
            for method in ("original", "window"):
                score = frame[f"{method}_score"]
                ng = score > frame[f"{method}_threshold"]
                normal = frame.label == 0
                large = frame.defect_fraction >= 0.01
                metrics.append(
                    (
                        category,
                        seed,
                        method,
                        roc_auc_score(frame.label, score),
                        int((~ng & large).sum()),
                        int(large.sum()),
                        int((ng & normal).sum()),
                        int(normal.sum()),
                    )
                )
            print(category, seed, flush=True)
    out = args.results / "analysis/rgb_pooling"
    out.mkdir(exist_ok=True, parents=True)
    pd.concat(decisions).to_csv(out / "decisions.csv", index=False)
    pd.DataFrame(
        calibration,
        columns=["category", "seed", "file", "original_score", "window_score"],
    ).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(
        metrics,
        columns=[
            "category",
            "seed",
            "method",
            "image_auroc",
            "large_misses",
            "large_decisions",
            "false_alarms",
            "normal_decisions",
        ],
    ).to_csv(out / "per_run.csv", index=False)


if __name__ == "__main__":
    main()
