"""Create figures from saved predictions; test labels are used only for analysis."""

import argparse
import json
from pathlib import Path
import sys
import cv2
import os

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "tmp/matplotlib")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.methods import (
    full_map,
    greedy_coreset_indices,
    normalize,
    quarter_bank_size,
    read_rgb,
    spatial_medoids,
)
from industrial_ad.demo import overlay
from industrial_ad.protocol import CATEGORIES, save_json

NAMES = {
    "template": "RGB template",
    "official": "AnomalyDINO",
    "medoid25": "25% block medoids",
    "medoid50": "50% block medoids",
    "random25": "25% random patches",
    "coreset25": "25% greedy",
}

REPORT_EXAMPLES = (
    "candle/test/bad/054.JPG",
    "capsules/test/bad/004.JPG",
    "chewinggum/test/good/384.JPG",
    "fryum/test/bad/097.JPG",
    "pipe_fryum/test/good/344.JPG",
)


def memory_selection_figure(out):
    """Run the three selectors on a synthetic view with four edge patches."""
    angles = np.array(
        [
            [4, 10, 19, 24],
            [7, 72, 83, 13],
            [16, 77, 88, 9],
            [27, 21, 2, 6],
        ],
        dtype=np.float32,
    )
    grid = angles.shape
    radians = np.deg2rad(angles.ravel())
    features = np.column_stack((np.cos(radians), np.sin(radians)))
    budget = quarter_bank_size(grid)
    medoids = spatial_medoids(features, grid)
    matches = (medoids[:, None, :] == normalize(features)[None, :, :]).all(axis=2)
    medoid_indices = np.nonzero(matches)[1]
    random_indices = np.random.default_rng(1).choice(len(features), budget, replace=False)
    greedy_indices = greedy_coreset_indices(features, budget)
    panels = (
        ("Reference", "16 patches", ()),
        ("Block medoids", "4 kept", medoid_indices),
        ("Random", "4 kept", random_indices),
        ("Greedy", "4 kept", greedy_indices),
    )
    fig, axes = plt.subplots(1, 4, figsize=(3.25, 1.18))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.17, top=0.80, wspace=0.21)
    for ax, (label, count, kept) in zip(axes, panels):
        ax.set(xlim=(-0.08, 4.08), ylim=(4.08, -0.08), aspect="equal")
        ax.set_axis_off()
        ax.set_title(label, color="#132b3e", fontsize=7.2, pad=4)
        for (row, col), angle in np.ndenumerate(angles):
            ax.add_patch(
                Rectangle((col, row), 1, 1, facecolor=plt.cm.Blues(0.24 + angle / 160),
                          edgecolor="white", linewidth=0.6)
            )
        for row, col in ((0, 0), (0, 2), (2, 0), (2, 2)):
            ax.add_patch(
                Rectangle((col, row), 2, 2, fill=False, edgecolor="#385066", linewidth=0.75)
            )
        for index in kept:
            row, col = divmod(index, grid[1])
            ax.plot(
                col + 0.5, row + 0.5, "o", color="#184d43",
                markeredgecolor="white", markeredgewidth=0.6, markersize=5,
            )
        ax.text(
            0.5, -0.10, count, transform=ax.transAxes,
            ha="center", va="top", fontsize=7.2, color="#385066",
        )
    fig.savefig(out / "memory_selection.pdf")
    plt.close(fig)


def pipeline(out):
    fig, ax = plt.subplots(figsize=(6.4, 4.9))
    ax.set(xlim=(0, 6.4), ylim=(-0.1, 4.95))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=.06",
                facecolor=color,
                edgecolor="#385066",
                linewidth=1.1,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=12.5,
            color="#132b3e",
            linespacing=1.4,
        )

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=12,
                color="#385066",
                linewidth=1.2,
            )
        )

    box(
        0.12,
        3.65,
        6.1,
        0.66,
        "Shared references and query\nSame resize, crop, and reference rotations",
        "#e1eef4",
    )
    box(
        0.12,
        2.25,
        2.75,
        0.88,
        "RGB closest template\nDifference + smoothing\n3 x 3 opening / closing",
        "#f1e9da",
    )
    box(
        3.47,
        2.25,
        2.75,
        0.88,
        "DINOv2 patch memory\nFull or compressed bank\nPCA query mask",
        "#dceddf",
    )
    box(0.12, 1.05, 2.75, 0.70, "Pixel difference map\nTop 1% image score", "#f1e9da")
    box(3.47, 1.05, 2.75, 0.70, "Nearest-patch map\nTop 1% image score", "#dceddf")
    box(
        0.12,
        0.02,
        6.1,
        0.55,
        "20 held-out normals set threshold\nImage score gives OK / NG",
        "#fff2d9",
    )
    for x in [1.49, 4.84]:
        arrow((x, 3.58), (x, 3.22))
        arrow((x, 2.18), (x, 1.85))
        arrow((x, 0.98), (x, 0.65))
    ax.text(
        3.2,
        4.66,
        "Shared data, separate scoring branches",
        ha="center",
        fontsize=14,
        weight="bold",
    )
    fig.savefig(out / "pipeline.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dataset_figure(root, manifest, out):
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
    for j, c in enumerate(CATEGORIES):
        spec = manifest["categories"][c]
        good = next(p for p in spec["test"] if "/good/" in p)
        bad = next(p for p in spec["test"] if "/bad/" in p)
        for i, p in enumerate([good, bad]):
            rgb = read_rgb(root / p)
            axes[i, j].imshow(rgb)
            if i:
                mask = cv2.imread(str(root / spec["masks"][p]), 0) > 0
                axes[i, j].contour(
                    mask, levels=[0.5], colors=["#ff3b30"], linewidths=0.8
                )
            axes[i, j].axis("off")
        axes[0, j].set_title(c.replace("_", " "), fontsize=10)
    fig.text(0.01, 0.69, "Normal", rotation=90, va="center", fontsize=10)
    fig.text(0.01, 0.27, "Defective", rotation=90, va="center", fontsize=10)
    fig.tight_layout(rect=(0.025, 0, 1, 1))
    fig.savefig(out / "dataset.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def qualitative(results, root, manifest, out, shot=1, seed=0, examples=()):
    methods = ["template", "official", "medoid25"]
    if examples or all(
        (results / c / f"{shot}shot" / f"seed{seed}" / "coreset25/metrics.json").exists()
        for c in CATEGORIES
    ):
        methods.append("coreset25")
    cases = []
    for c in CATEGORIES:
        base = results / c / f"{shot}shot" / f"seed{seed}"
        needed = [base / m / "metrics.json" for m in methods]
        if not all(p.exists() for p in needed):
            continue
        predictions = {
            m: {
                r["file"]: r
                for r in json.loads((base / m / "predictions.json").read_text())
            }
            for m in methods
        }
        for p, r in predictions["official"].items():
            ours = predictions["medoid25"][p]
            mistake = (r["decision"] == "NG") != bool(r["label"])
            our_mistake = (ours["decision"] == "NG") != bool(ours["label"])
            # Frozen selection rule: errors first, then small normalized margins.
            margin = abs(r["score"] - r["threshold"]) / max(abs(r["threshold"]), 1e-8)
            cases.append(
                {
                    "category": c,
                    "file": p,
                    "mistake": mistake,
                    "our_mistake": our_mistake,
                    "rank": (not (mistake or our_mistake), margin),
                    "predictions": {m: x[p] for m, x in predictions.items()},
                }
            )
    cases.sort(key=lambda x: x["rank"])
    if examples:
        by_file = {case["file"]: case for case in cases}
        selected = [by_file[name] for name in examples]
    else:
        if not cases:
            return []
        # First diversify categories, then fill from remaining difficult cases.
        selected = []
        for case in cases:
            if case["category"] not in {x["category"] for x in selected}:
                selected.append(case)
                if len(selected) == 5:
                    break
        for case in cases:
            if len(selected) >= 5:
                break
            if case["file"] not in {x["file"] for x in selected}:
                selected.append(case)
    fig, axes = plt.subplots(
        len(selected), 2 + len(methods), figsize=(12, 1.80 * len(selected)), squeeze=False
    )
    details = []
    for i, case in enumerate(selected):
        c, p = case["category"], case["file"]
        rgb = read_rgb(root / p)
        mask = (
            cv2.imread(str(root / manifest["categories"][c]["masks"][p]), 0) > 0
            if "/bad/" in p
            else np.zeros(rgb.shape[:2], bool)
        )
        axes[i, 0].imshow(rgb)
        axes[i, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_ylabel(f"{i + 1}. {c}\n{Path(p).name}", fontsize=10)
        row = {
            "category": c,
            "file": p,
            "shot": shot,
            "seed": seed,
            "label": "defective" if mask.any() else "normal",
            "defect_area_percent": float(100 * mask.mean()),
            "methods": {},
        }
        panels = [rgb, np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255]
        for j, m in enumerate(methods, start=2):
            r = case["predictions"][m]
            run_dir = results / c / f"{shot}shot" / f"seed{seed}" / m
            amap = full_map(np.load(run_dir / r["map"]), rgb.shape)
            _, merged = overlay(rgb, amap, 0.7 if m == "template" else 0.30)
            axes[i, j].imshow(merged)
            panels.append(merged)
            axes[i, j].set_xlabel(
                f"{r['score']:.3f} / {r['threshold']:.3f}   {r['decision']}",
                fontsize=10, labelpad=2,
            )
            error = (
                ("false negative" if r["label"] else "false positive")
                if (r["decision"] == "NG") != bool(r["label"])
                else "correct image decision"
            )
            row["methods"][m] = {
                "score": r["score"],
                "threshold": r["threshold"],
                "decision": r["decision"],
                "outcome": error,
            }
        # Zoom the same defect region in every panel. Normal images use the
        # highest official activation. This is visualization after evaluation.
        if mask.any():
            yy, xx = np.where(mask)
            cx, cy = int((xx.min() + xx.max()) / 2), int((yy.min() + yy.max()) / 2)
            radius = max(35, int(max(xx.max() - xx.min(), yy.max() - yy.min()) * 0.7))
        else:
            method = (
                "template"
                if case["predictions"]["template"]["decision"] == "NG"
                else methods[-1]
            )
            r = case["predictions"][method]
            amap = full_map(
                np.load(
                    results / c / f"{shot}shot" / f"seed{seed}" / method / r["map"]
                ),
                rgb.shape,
            )
            cy, cx = np.unravel_index(np.argmax(amap), amap.shape)
            radius = 60
        x0, x1 = max(0, cx - radius), min(rgb.shape[1], cx + radius)
        y0, y1 = max(0, cy - radius), min(rgb.shape[0], cy + radius)
        for ax, panel in zip(axes[i], panels):
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor="#ffffff",
                    linewidth=0.65,
                )
            )
            inset = ax.inset_axes([0.61, 0.01, 0.38, 0.38])
            inset.imshow(panel[y0:y1, x0:x1])
            inset.set_xticks([])
            inset.set_yticks([])
            for spine in inset.spines.values():
                spine.set_color("white")
                spine.set_linewidth(0.65)
        for ax in axes[i]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        if i == 0:
            for j, title in enumerate(
                ["Input", "Ground truth", *(NAMES[m] for m in methods)]
            ):
                axes[i, j].set_title(title, fontsize=11, pad=6)
        details.append(row)
    fig.tight_layout(h_pad=0.6, w_pad=0.15)
    fig.savefig(
        out / "qualitative.png", dpi=220, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    save_json(out / "qualitative_cases.json", details)
    return details


def learning_curves(results, out):
    import pandas as pd

    path = results / "summary.csv"
    if not path.exists():
        return
    frame = pd.read_csv(path)
    if not frame["complete"].any():
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for m, color in [
        ("template", "#64748b"),
        ("official", "#26658c"),
        ("medoid25", "#38845a"),
    ]:
        f = frame[(frame.method == m) & frame.complete].sort_values("shot")
        for ax, metric, title in zip(
            axes, ["image_auroc", "pixel_auroc"], ["Image AUROC", "Pixel AUROC"]
        ):
            ax.errorbar(
                f.shot,
                100 * f[metric + "_mean"],
                yerr=100 * f[metric + "_std"],
                marker="o",
                capsize=3,
                label=NAMES[m],
                color=color,
            )
            ax.set(
                xlabel="Normal reference images",
                ylabel=title + " (%)",
                xticks=[1, 2, 4, 8],
            )
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "shot_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    # A stacked layout keeps labels readable at one report-column width.
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7}):
        paired_path = results / "paired_image_auroc.csv"
        show_deltas = paired_path.exists() and set(
            frame.loc[(frame.method == "coreset25") & frame.complete, "shot"]
        ) == {1, 2, 4, 8}
        panels = 3 if show_deltas else 2
        fig, axes = plt.subplots(panels, 1, figsize=(3.25, 1.6 * panels), sharex=True)
        for m, color in [
            ("template", "#64748b"),
            ("official", "#26658c"),
            ("medoid25", "#38845a"),
        ]:
            f = frame[(frame.method == m) & frame.complete].sort_values("shot")
            for ax, metric, label in zip(
                axes,
                ["image_auroc", "pixel_auroc"],
                ["Image AUROC (%)", "Pixel AUROC (%)"],
            ):
                ax.errorbar(
                    f.shot,
                    100 * f[metric + "_mean"],
                    yerr=100 * f[metric + "_std"],
                    marker="o",
                    markersize=3,
                    capsize=2,
                    linewidth=1,
                    label=NAMES[m].replace(" block", ""),
                    color=color,
                )
                ax.set(ylabel=label, xticks=[1, 2, 4, 8])
                ax.grid(alpha=0.2)
        axes[0].legend(loc="center", framealpha=0.9)
        if show_deltas:
            paired = pd.read_csv(paired_path)
            ax = axes[2]
            ax.axhline(0, color="0.5", ls=":", lw=0.9)
            for method, label, color, marker in [
                ("medoid25", "Block medoids", "#38845a", "o"),
                ("coreset25", "Greedy", "#8d4d8b", "s"),
                ("tile25", "Tiled greedy", "#c47918", "D"),
            ]:
                if method not in paired:
                    continue
                rows = paired.dropna(subset=[method, "official"]).copy()
                rows["delta"] = 100 * (rows[method] - rows["official"])
                by_shot = rows.groupby(["shot", "seed"]).delta.mean().groupby(level="shot")
                means = by_shot.mean()
                ax.errorbar(means.index, means, yerr=by_shot.std(ddof=0),
                            marker=marker, color=color, label=label, ms=3, capsize=2, lw=1)
            ax.set_ylabel("Image AUROC\nchange (points)")
            ax.grid(alpha=0.2)
            ax.legend(loc="center right", fontsize=6, framealpha=0.9)
        axes[-1].set_xlabel("Normal reference images")
        fig.tight_layout(pad=0.5, h_pad=0.5)
        fig.savefig(out / "shot_curves_column.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    p.add_argument("--output-dir", type=Path, default=ROOT / "report/figures")
    p.add_argument("--shot", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--report-cases",
        action="store_true",
        help="Render the five report examples at four shots and seed zero.",
    )
    a = p.parse_args()
    if a.report_cases:
        a.shot, a.seed = 4, 0
    results, root = Path(a.results), Path(a.data_root)
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((results / "manifest.json").read_text())
    pipeline(out)
    memory_selection_figure(out)
    dataset_figure(root, manifest, out)
    cases = qualitative(
        results, root, manifest, out, a.shot, a.seed,
        REPORT_EXAMPLES if a.report_cases else (),
    )
    learning_curves(results, out)
    print(
        f"Generated pipeline, dataset and {len(cases)} measured qualitative examples."
    )


if __name__ == "__main__":
    main()
