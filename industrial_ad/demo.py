"""Local image upload demo; thresholds are fitted on held-out normals only."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .features import Features
from .methods import make_detector, read_rgb, full_map
from .metrics import threshold95
from .official import limit_cpu_threads
from .protocol import CATEGORIES, make_manifest


def overlay(rgb, anomaly, vmax):
    # A fixed, calibration-derived scale; never independently stretch each image.
    level = np.clip(anomaly / max(float(vmax), 1e-8), 0, 1)
    heat = cv2.cvtColor(
        cv2.applyColorMap((255 * level).astype(np.uint8), cv2.COLORMAP_INFERNO),
        cv2.COLOR_BGR2RGB,
    )
    merged = np.clip(0.55 * rgb + 0.45 * heat, 0, 255).astype(np.uint8)
    return heat, merged


class Inspector:
    def __init__(self, data_root, device="auto"):
        self.root = Path(data_root).resolve()
        self.manifest = make_manifest(self.root)
        self.extractor = Features(device=device)
        self.key = None
        self.detector = None

    def fit(self, category, shot, seed, method):
        key = category, int(shot), int(seed), method
        if key == self.key:
            return
        c = self.manifest["categories"][category]
        self.detector = make_detector(
            self.extractor,
            [self.root / p for p in c["references"][f"{int(shot)}/{int(seed)}"]],
            method,
            int(seed),
        )
        scores, clips = [], []
        for p in c["calibration"]:
            rgb = read_rgb(self.root / p)
            score, amap = self.detector.predict(rgb)
            scores.append(score)
            clips.append(float(np.quantile(amap, 0.995)))
        self.threshold = threshold95(scores)
        self.vmax = max(clips)
        self.key = key

    def inspect(self, rgb, category="candle", shot=1, seed=0, method="medoid25"):
        if rgb is None:
            raise ValueError("Choose a product image first.")
        self.fit(category, shot, seed, method)
        rgb = np.asarray(rgb, np.uint8)
        score, amap = self.detector.predict(rgb)
        amap = full_map(amap, rgb.shape)
        heat, merged = overlay(rgb, amap, self.vmax)
        decision = "NG" if score > self.threshold else "OK"
        return (
            score,
            decision,
            heat,
            merged,
            {
                "threshold": self.threshold,
                "decision_rule": "NG if score > threshold",
                "calibration": "95th percentile of first 20 sorted normal training images",
                "score_is_probability": False,
                "heatmap_upper_limit": self.vmax,
                "method": method,
                "references": int(shot),
                "seed": int(seed),
            },
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    import platform

    limit_cpu_threads(1 if platform.system() == "Darwin" else 4)
    import gradio as gr

    # On macOS, FAISS/OpenMP can crash when invoked inside a web worker thread.
    # A fresh main-thread inference process also isolates independent uploads.
    import subprocess
    import sys
    import tempfile
    from PIL import Image

    def inspect_upload(rgb, category, shot, seed, method):
        if rgb is None:
            raise gr.Error("Choose a product image first.")
        with tempfile.TemporaryDirectory(prefix="inspection-") as directory:
            directory = Path(directory)
            image_path = directory / "input.png"
            Image.fromarray(np.asarray(rgb, np.uint8)).save(image_path)
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "industrial_ad.predict",
                    "--data-root",
                    str(Path(args.data_root).resolve()),
                    "--device",
                    args.device,
                    "--image",
                    str(image_path),
                    "--output",
                    str(directory / "output"),
                    "--category",
                    category,
                    "--shot",
                    str(int(shot)),
                    "--seed",
                    str(int(seed)),
                    "--method",
                    method,
                ],
                text=True,
                capture_output=True,
            )
            if process.returncode:
                raise gr.Error("Inspection failed. " + process.stderr[-1200:])
            result = json.loads((directory / "output/prediction.json").read_text())
            return (
                result["score"],
                result["decision"],
                np.asarray(Image.open(directory / "output/heatmap.png")),
                np.asarray(Image.open(directory / "output/overlay.png")),
                result["details"],
            )

    with gr.Blocks(title="Few-shot product inspection") as demo:
        gr.Markdown(
            "# Few-shot product inspection\nUpload an image from the selected product category. "
            "The decision threshold uses 20 held-out normal training images. Scores are not probabilities."
        )
        with gr.Row():
            image = gr.Image(label="Product image", type="numpy", image_mode="RGB")
            with gr.Column():
                category = gr.Dropdown(
                    list(CATEGORIES), value="candle", label="Category"
                )
                method = gr.Dropdown(
                    ["template", "official", "medoid25", "coreset25", "tile25"],
                    value="medoid25",
                    label="Method",
                )
                shot = gr.Dropdown([1, 2, 4, 8], value=1, label="Normal references")
                seed = gr.Dropdown([0, 1, 2], value=0, label="Reference seed")
                button = gr.Button("Inspect image", variant="primary")
                score = gr.Number(label="Anomaly score")
                decision = gr.Textbox(label="Decision")
        with gr.Row():
            heat = gr.Image(label="Anomaly heatmap", type="numpy")
            merged = gr.Image(label="Prediction overlay", type="numpy")
        details = gr.JSON(label="Threshold and settings")
        # A new input or setting invalidates the preceding prediction.
        # Keep an old OK/NG decision from appearing to describe a different image.
        for control in [image, category, method, shot, seed]:
            control.change(
                lambda: (None, "", None, None, None),
                inputs=None,
                outputs=[score, decision, heat, merged, details],
            )
        button.click(
            inspect_upload,
            [image, category, shot, seed, method],
            [score, decision, heat, merged, details],
        )
    demo.queue().launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
