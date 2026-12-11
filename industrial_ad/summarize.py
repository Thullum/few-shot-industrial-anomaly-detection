"""Aggregate categories equally, then report variability across seeds."""

import argparse
import json
from pathlib import Path
import pandas as pd
from .protocol import CATEGORIES, SHOTS, SEEDS, save_json


def summarize(output):
    output = Path(output)
    records = [
        json.loads(p.read_text()) for p in output.glob("*/*/seed*/*/metrics.json")
    ]
    if not records:
        raise ValueError(f"No finished experiment records in {output}")
    df = pd.DataFrame(records)
    df.drop(columns=["benchmark"]).to_csv(output / "per_run.csv", index=False)
    rows = []
    for (method, shot), group in df.groupby(["method", "shot"]):
        row = {"method": method, "shot": int(shot), "runs": len(group)}
        complete = len(group) == len(CATEGORIES) * len(SEEDS) and all(
            set(g.category) == set(CATEGORIES) for _, g in group.groupby("seed")
        )
        row["complete"] = bool(complete)
        for metric in ["image_auroc", "pixel_auroc"]:
            valid = group.dropna(subset=[metric])
            if not complete or len(valid) != len(group):
                row[metric + "_mean"] = row[metric + "_std"] = None
            else:
                # Mean over six categories within each seed, then population std
                # across the three required seeds (ddof=0, stated in report).
                macro = valid.groupby("seed")[metric].mean().sort_index()
                row[metric + "_mean"] = float(macro.mean())
                row[metric + "_std"] = float(macro.std(ddof=0))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)

    def std_population(values):
        return values.std(ddof=0)

    category = df.groupby(["method", "shot", "category"])[
        ["image_auroc", "pixel_auroc"]
    ].agg(["mean", std_population, "count"])
    category.to_csv(output / "per_category.csv")
    needed = {
        (c, k, s, m)
        for c in CATEGORIES
        for k in SHOTS
        for s in SEEDS
        for m in ["template", "official", "medoid25"]
    }
    have = {
        (r["category"], r["shot"], r["seed"], r["method"])
        for r in records
        if r["pixel_auroc"] is not None
    }
    missing = sorted(needed - have)
    status = {
        "required_runs": len(needed),
        "finished_runs_with_pixel_metrics": len(needed & have),
        "complete": not missing,
        "missing": missing,
        "std_convention": "population, ddof=0",
        "summary": rows,
    }
    save_json(output / "status.json", status)
    # Paired comparisons are computed from exactly matching category/shot/seed rows.
    paired = df.pivot(
        index=["category", "shot", "seed"], columns="method", values="image_auroc"
    )
    if "official" in paired and "medoid25" in paired:
        paired["medoid25_minus_official"] = paired["medoid25"] - paired["official"]
    paired.to_csv(output / "paired_image_auroc.csv")
    print(
        f"Completed {len(needed & have)}/{len(needed)} required category/shot/seed/method runs."
    )
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="results/main")
    summarize(p.parse_args().output)
