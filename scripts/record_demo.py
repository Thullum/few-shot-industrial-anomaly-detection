"""Encode a clearly labeled walkthrough of actual saved product predictions."""

import argparse
import json
from pathlib import Path
import sys
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.methods import read_rgb, full_map
from industrial_ad.demo import overlay


def font(size):
    for p in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/main")
    parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    a = parser.parse_args()
    cases = json.loads((ROOT / "report/figures/qualitative_cases.json").read_text())
    # Include clear normal/defective decisions as well as the five difficult
    # report examples. Every frame still comes from a saved measured prediction.
    initial_run = Path(a.results) / "candle/1shot/seed0/medoid25"
    if (initial_run / "predictions.json").exists():
        predictions = json.loads((initial_run / "predictions.json").read_text())
        introductory = []
        for label in [0, 1]:
            correct = [
                r
                for r in predictions
                if r["label"] == label and (r["decision"] == "NG") == bool(label)
            ]
            if correct:
                r = max(correct, key=lambda r: abs(r["score"] - r["threshold"]))
                introductory.append(
                    {
                        "file": r["file"],
                        "category": "candle",
                        "shot": 1,
                        "seed": 0,
                        "label": "defective" if label else "normal",
                        "methods": {
                            "medoid25": {
                                k: r[k] for k in ["score", "threshold", "decision"]
                            }
                        },
                    }
                )
                introductory[-1]["methods"]["medoid25"]["outcome"] = "correct decision"
        cases = introductory + cases
    out = ROOT / "output/demo"
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, case in enumerate(cases):
        p = case["file"]
        rgb = read_rgb(Path(a.data_root) / p)
        method = "medoid25"
        r = case["methods"][method]
        run = (
            Path(a.results)
            / case["category"]
            / f"{case['shot']}shot"
            / f"seed{case['seed']}"
            / method
        )
        record = next(
            x
            for x in json.loads((run / "predictions.json").read_text())
            if x["file"] == p
        )
        anomaly = full_map(np.load(run / record["map"]), rgb.shape)
        heat, merged = overlay(rgb, anomaly, 0.7)
        frame = Image.new("RGB", (1280, 800), "#f7f8fa")
        draw = ImageDraw.Draw(frame)
        draw.text(
            (35, 24), "Few-shot product inspection", font=font(30), fill="#172b3a"
        )
        draw.text(
            (35, 69),
            "Recorded model outputs | DINOv2-S/14 | about 25% memory retention",
            font=font(19),
            fill="#516474",
        )
        for x, title, array in zip(
            [35, 455, 875],
            ["Product image", "Anomaly heatmap", "Prediction overlay"],
            [rgb, heat, merged],
        ):
            draw.text((x, 132), title, font=font(21), fill="#172b3a")
            panel = Image.fromarray(array)
            panel.thumbnail((370, 420))
            frame.paste(
                panel, (x + (370 - panel.width) // 2, 178 + (420 - panel.height) // 2)
            )
        draw.text(
            (35, 634),
            f"{case['category']} / {Path(p).name} | {case['shot']}-shot, seed {case['seed']} | Ground truth: {case['label']}",
            font=font(20),
            fill="#172b3a",
        )
        color = "#b42318" if r["decision"] == "NG" else "#18714b"
        draw.text(
            (35, 677),
            f"Score {r['score']:.4f}    Threshold {r['threshold']:.4f}    Decision {r['decision']}",
            font=font(27),
            fill=color,
        )
        draw.text(
            (880, 683),
            r["outcome"].capitalize(),
            font=font(21),
            fill="#b42318" if "false" in r["outcome"] else "#18714b",
        )
        draw.text(
            (35, 733),
            "NG if score > calibration 95th percentile. Scores are not probabilities. Fixed heatmap scale 0-0.7.",
            font=font(17),
            fill="#516474",
        )
        draw.text(
            (35, 765),
            "Product photographs from VisA (Zou et al., ECCV 2022), CC BY 4.0. Heatmap and overlay from the block-medoid model.",
            font=font(15),
            fill="#516474",
        )
        frame.save(out / f"example_{i + 1}.png")
        frames.append(np.asarray(frame))
    with imageio.get_writer(
        out / "anomaly_walkthrough.mp4",
        fps=10,
        codec="libx264",
        quality=8,
        macro_block_size=16,
    ) as writer:
        for frame in frames:
            for _ in range(60):
                writer.append_data(frame)
    (out / "predictions.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(out / "anomaly_walkthrough.mp4")


if __name__ == "__main__":
    main()
