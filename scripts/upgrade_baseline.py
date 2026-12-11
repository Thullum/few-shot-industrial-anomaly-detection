"""Preserve the original RGB experiment and evaluate fixed grayscale morphology.

Test maps before morphology already exist. Reusing those float32 maps is exactly
equivalent to recomputing the unchanged RGB difference and Gaussian filter.
Calibration predictions are recomputed from normal training images. No parameter
is selected from test labels, and the original baseline remains available.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.features import Features
from industrial_ad.methods import (
    make_detector,
    read_rgb,
    full_map,
    template_postprocess,
)
from industrial_ad.metrics import PixelAUROC, image_metrics, threshold95
from industrial_ad.official import limit_cpu_threads, mean_top1p
from industrial_ad.protocol import save_json
from industrial_ad.run import METHOD_VERSIONS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    p.add_argument("--device", default="mps")
    p.add_argument("--categories", nargs="+")
    a = p.parse_args()
    limit_cpu_threads(1)
    results, root = Path(a.results), Path(a.data_root).resolve()
    manifest = json.loads((results / "manifest.json").read_text())
    features = Features(a.device)
    groups = sorted(results.glob("*/*shot/seed*"))
    if a.categories:
        groups = [q for q in groups if q.parts[-3] in a.categories]
    for parent in groups:
        old, dest = parent / "template_raw", parent / "template"
        if not old.exists():
            record = json.loads((dest / "metrics.json").read_text())
            if record.get("method_version") == METHOD_VERSIONS["template"]:
                raise RuntimeError(f"Original baseline archive missing: {parent}")
            dest.rename(old)
            record.update(
                method="template_raw", method_version=METHOD_VERSIONS["template_raw"]
            )
            save_json(old / "metrics.json", record)
        if (dest / "metrics.json").exists():
            print("Resume", dest, flush=True)
            continue
        dest.mkdir(exist_ok=True)
        for name in ["references.json"]:
            shutil.copy2(old / name, dest / name)
        refs = json.loads((old / "references.json").read_text())
        detector = make_detector(
            features, [root / q for q in refs["references"]], "template"
        )
        cal = [detector.predict(read_rgb(root / q))[0] for q in refs["calibration"]]
        threshold = threshold95(cal)
        save_json(
            dest / "calibration.json",
            {
                "files": refs["calibration"],
                "scores": cal,
                "threshold": threshold,
                "quantile": 0.95,
                "quantile_method": "linear",
                "decision": "NG if score > threshold",
            },
        )
        pixel = PixelAUROC(dest / "pixel_work")
        rows = json.loads((old / "predictions.json").read_text())
        (dest / "maps").mkdir(exist_ok=True)
        for i, row in enumerate(rows):
            amap = template_postprocess(np.load(old / row["map"]))
            score = float(mean_top1p(amap.ravel()))
            np.save(dest / row["map"], amap)
            rgb = read_rgb(root / row["file"])
            if i == 0:
                actual_score, actual_map = detector.predict(rgb)
                np.testing.assert_array_equal(actual_map, amap)
                assert actual_score == score
            native = full_map(amap, rgb.shape)
            mask_path = manifest["categories"][row["file"].split("/")[0]]["masks"].get(
                row["file"]
            )
            mask = (
                cv2.imread(str(root / mask_path), 0) > 0
                if row["label"]
                else np.zeros(native.shape, bool)
            )
            pixel.add(native, mask)
            row.update(
                score=score,
                threshold=threshold,
                decision="NG" if score > threshold else "OK",
            )
        save_json(dest / "predictions.json", rows)
        metrics = json.loads((old / "metrics.json").read_text())
        metrics.update(
            image_metrics(
                [r["label"] for r in rows], [r["score"] for r in rows], threshold
            )
        )
        metrics.update(
            method="template",
            method_version=METHOD_VERSIONS["template"],
            pixel_auroc=pixel.finish(),
            threshold=threshold,
            benchmark=None,
            morphology={
                "kernel": [3, 3],
                "operations": ["open", "close"],
                "iterations": 1,
                "selection": "fixed to address the brief; no test-metric tuning",
            },
            map_reuse="Original float32 pre-morphology maps; first query checked bit-for-bit against fresh inference",
        )
        save_json(dest / "metrics.json", metrics)
        print(dest, metrics["image_auroc"], metrics["pixel_auroc"], flush=True)


if __name__ == "__main__":
    main()
