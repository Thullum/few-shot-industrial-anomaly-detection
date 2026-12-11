"""Categorize observed decisions without assigning unverified visual causes."""

import argparse
import json
from pathlib import Path
import sys
import cv2
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.protocol import save_json


def size_bin(percent):
    return "<0.1%" if percent < 0.1 else "0.1-1%" if percent < 1 else ">=1%"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    a = p.parse_args()
    root, results = Path(a.data_root), Path(a.results)
    manifest = json.loads((results / "manifest.json").read_text())
    areas = {}
    for spec in manifest["categories"].values():
        for image, mask in spec["masks"].items():
            m = cv2.imread(str(root / mask), 0)
            if m is None:
                raise ValueError(mask)
            areas[image] = float(100 * (m > 0).mean())
    rows = []
    for run in sorted(results.glob("*/*shot/seed*/*/metrics.json")):
        metrics = json.loads(run.read_text())
        for r in json.loads((run.parent / "predictions.json").read_text()):
            truth, predicted = bool(r["label"]), r["decision"] == "NG"
            outcome = (
                "TP"
                if truth and predicted
                else "FN"
                if truth
                else "FP"
                if predicted
                else "TN"
            )
            area = areas.get(r["file"], 0.0)
            rows.append(
                {
                    **{k: metrics[k] for k in ["category", "shot", "seed", "method"]},
                    "file": r["file"],
                    "label": r["label"],
                    "score": r["score"],
                    "threshold": r["threshold"],
                    "outcome": outcome,
                    "defect_area_percent": area,
                    "size_bin": size_bin(area) if truth else "normal",
                    "error_group": f"missed defect {size_bin(area)}"
                    if outcome == "FN"
                    else "normal false alarm"
                    if outcome == "FP"
                    else "correct",
                }
            )
    df = pd.DataFrame(rows)
    out = results / "analysis"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "decisions.csv", index=False)
    groups = []
    for (method, shot, size), g in df[df.label == 1].groupby(
        ["method", "shot", "size_bin"]
    ):
        groups.append(
            {
                "method": method,
                "shot": int(shot),
                "size_bin": size,
                "missed": int((g.outcome == "FN").sum()),
                "decisions": len(g),
                "miss_rate": float((g.outcome == "FN").mean()),
                "unique_images": g.file.nunique(),
            }
        )
    pd.DataFrame(groups).to_csv(out / "miss_rate_by_size.csv", index=False)
    normal = df[df.label == 0]
    normal.assign(false_alarm=normal.outcome == "FP").groupby(
        ["method", "shot", "category"]
    ).agg(
        false_alarms=("false_alarm", "sum"),
        decisions=("outcome", "size"),
        false_alarm_rate=("false_alarm", "mean"),
    ).to_csv(out / "false_alarm_by_category.csv")
    save_json(
        out / "error_analysis.json",
        {
            "complete": True,
            "rows": len(df),
            "bins_percent": [0, 0.1, 1, 100],
            "scope": "all completed runs; report table uses four shots and three seeds",
            "denominators": "image-seed decisions; each image repeats across seeds, not independent observations",
            "aggregation": "pooled descriptive counts, not category-macro AUROC or a confidence interval",
            "selection": "exploratory error analysis only; bins and labels never tune the method",
            "causality": "No pose, lighting, or background cause inferred from category name",
        },
    )
    print("Categorized", len(df), "decisions", flush=True)


if __name__ == "__main__":
    main()
