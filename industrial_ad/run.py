"""Run/resume the required matrix and optional controlled memory ablations."""

import argparse
import gc
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from tqdm import tqdm
from .features import Features
from .methods import make_detector, read_rgb, full_map
from .metrics import PixelAUROC, image_metrics, threshold95
from .official import limit_cpu_threads
from .official_run import run_official
from .protocol import (
    CATEGORIES,
    SHOTS,
    SEEDS,
    make_manifest,
    save_json,
    manifest_hash,
    validate_evaluation_manifest,
)

METHOD_VERSIONS = {
    "template": "rgb-sigma1-open3-close3-v2",
    "template_raw": "rgb-sigma1-v1",
    "template_aligned": "rgb-sigma1-open3-close3-ecc-translation-v1",
    "official": "dinov2-official-v1",
    "medoid25": "dinov2-block2x2-v1",
    "medoid50": "dinov2-block1x2-v1",
    "random25": "dinov2-random-matched-v1",
    "coreset25": "dinov2-farthest-first-per-view-v1",
    "tile25": "dinov2-farthest-first-per-4x4-tile-v1",
}


def benchmark(detector, extractor, paths, count):
    if count <= 0:
        return None
    # Warm-up is not included. No feature cache is used in measured forwards.
    rgb = read_rgb(paths[0])
    for _ in range(3):
        detector.predict(rgb, use_cache=False)
    extractor.synchronize()
    if extractor.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    durations = []
    indices = np.linspace(0, len(paths) - 1, min(count, len(paths)), dtype=int)
    timed_paths = [paths[i] for i in indices]
    for p in timed_paths:
        extractor.synchronize()
        start = time.perf_counter()
        rgb = read_rgb(p)
        score, anomaly = detector.predict(rgb, use_cache=False)
        full_map(anomaly, rgb.shape)
        extractor.synchronize()
        durations.append(time.perf_counter() - start)
    peak = (
        int(torch.cuda.max_memory_allocated())
        if extractor.device.startswith("cuda")
        else None
    )
    return {
        "mean_seconds": float(np.mean(durations)),
        "std_seconds": float(np.std(durations, ddof=0)),
        "images": len(durations),
        "warmup": 3,
        "includes": "disk RGB decode, resize, frozen features (DINO only), PCA mask, CPU FAISS, full map",
        "feature_cache": False,
        "selection": "evenly spaced indices across the complete test order",
        "measured_files": ["/".join(Path(p).parts[-4:]) for p in timed_paths],
        "peak_cuda_allocated_bytes": peak,
        "device": extractor.device,
        "cpu_search_threads": torch.get_num_threads(),
    }


def run_one(args, extractor, manifest, category, shot, seed, method):
    root, output = Path(args.data_root).resolve(), Path(args.output)
    run_dir = output / category / f"{shot}shot" / f"seed{seed}" / method
    complete_path = run_dir / "metrics.json"
    mh = manifest_hash(manifest)
    if complete_path.exists():
        previous = json.loads(complete_path.read_text())
        if previous["manifest_sha256"] != mh:
            raise RuntimeError(
                f"Dataset/protocol changed; use a new output directory: {run_dir}"
            )
        if (
            method == "template"
            and previous.get("method_version") != METHOD_VERSIONS[method]
        ):
            raise RuntimeError(
                "Old template results need migration; run scripts/upgrade_baseline.py first."
            )
        print(f"Resume: {category} {shot} {seed} {method} already complete", flush=True)
        return
    c = manifest["categories"][category]
    references = [root / p for p in c["references"][f"{shot}/{seed}"]]
    test = c["test"]
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        run_dir / "references.json",
        {
            "references": c["references"][f"{shot}/{seed}"],
            "calibration": c["calibration"],
            "manifest_sha256": mh,
        },
    )
    build_start = time.perf_counter()
    detector = make_detector(extractor, references, method, seed)
    build_time = time.perf_counter() - build_start
    cal_scores = [detector.predict(read_rgb(root / p))[0] for p in c["calibration"]]
    threshold = threshold95(cal_scores)
    save_json(
        run_dir / "calibration.json",
        {
            "files": c["calibration"],
            "scores": cal_scores,
            "threshold": threshold,
            "quantile": 0.95,
            "quantile_method": "linear",
            "decision": "NG if score > threshold",
        },
    )
    if method == "official":
        official_scores, _, _ = run_official(
            extractor, root, category, references, run_dir / "upstream"
        )
    px = PixelAUROC(run_dir / "pixel_work") if not args.image_only else None
    predictions, labels, scores = [], [], []
    map_dir = run_dir / "maps"
    map_dir.mkdir(exist_ok=True)
    for relative in tqdm(test, desc=f"{category} {shot}shot seed{seed} {method}"):
        rgb = read_rgb(root / relative)
        label = int(Path(relative).parent.name == "bad")
        if method == "official":
            sub = Path(relative).parent.name
            stem = Path(relative).stem
            amap = np.load(
                run_dir
                / f"upstream/anomaly_maps/seed=0/{category}/test/{sub}/{stem}.npy"
            )
            score = float(official_scores[f"{sub}/{Path(relative).name}"])
            # Verify our inference/demo implementation against actual upstream output.
            if not predictions:
                own_score, own_map = detector.predict(rgb)
                if (
                    not np.allclose(own_map, amap, atol=2e-6, rtol=1e-5)
                    or abs(score - own_score) > 2e-6
                ):
                    raise AssertionError("Official/demo inference parity failed.")
        else:
            score, amap = detector.predict(rgb)
        key = f"{Path(relative).parent.name}__{Path(relative).stem}"
        np.save(map_dir / (key + ".npy"), amap.astype(np.float32))
        if px:
            resized = full_map(amap, rgb.shape)
            if label:
                mask = cv2.imread(
                    str(root / c["masks"][relative]), cv2.IMREAD_GRAYSCALE
                )
                if mask is None or mask.shape != resized.shape:
                    raise ValueError(f"Missing/mismatched mask: {relative}")
                mask = mask > 0
            else:
                mask = np.zeros(resized.shape, dtype=bool)
            px.add(resized, mask)
        labels.append(label)
        scores.append(score)
        predictions.append(
            {
                "file": relative,
                "label": label,
                "score": score,
                "threshold": threshold,
                "decision": "NG" if score > threshold else "OK",
                "map": f"maps/{key}.npy",
            }
        )
    save_json(run_dir / "predictions.json", predictions)
    metrics = image_metrics(labels, scores, threshold)
    metrics["pixel_auroc"] = px.finish() if px else None
    metrics.update(
        {
            "category": category,
            "shot": shot,
            "seed": seed,
            "method": method,
            "method_version": METHOD_VERSIONS[method],
            "manifest_sha256": mh,
            "device": extractor.device,
            "resolution": 448,
            "test_count": len(test),
            "threshold": threshold,
            "calibration_count": 20,
            "bank_vector_bytes": detector.memory_bytes,
            "bank_vectors": len(detector.bank) if hasattr(detector, "bank") else None,
            "full_bank_vectors": getattr(detector, "full_count", None),
            "build_seconds_cached": build_time,
            "official_function_executed": method == "official",
            "pixel_protocol": "all native-resolution test pixels, float32 maps, exact ranking"
            if px
            else "not evaluated",
            "benchmark": benchmark(
                detector, extractor, [root / p for p in test], args.benchmark_images
            ),
        }
    )
    save_json(complete_path, metrics)
    print(json.dumps(metrics), flush=True)
    del detector
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    parser.add_argument("--output", default="results/main")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--categories", nargs="+", choices=CATEGORIES, default=list(CATEGORIES)
    )
    parser.add_argument(
        "--shots", nargs="+", type=int, choices=SHOTS, default=list(SHOTS)
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHOD_VERSIONS),
        default=["template", "official", "medoid25"],
    )
    parser.add_argument("--benchmark-images", type=int, default=10)
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="Require saved features and masks for a matched bank comparison.",
    )
    parser.add_argument(
        "--image-only",
        action="store_true",
        help="Diagnostic only; not sufficient for final submission.",
    )
    parser.add_argument(
        "--num-threads", type=int, default=1 if platform.system() == "Darwin" else 4
    )
    args = parser.parse_args()
    if args.cache_only and args.benchmark_images > 0:
        parser.error("--cache-only requires --benchmark-images 0")
    limit_cpu_threads(args.num_threads)
    np.random.seed(0)
    torch.manual_seed(0)
    manifest = make_manifest(
        args.data_root
    )  # Always the same complete six-category manifest.
    from .official import ROOT

    validate_evaluation_manifest(
        manifest, ROOT / "third_party/spot-diff/split_csv/1cls.csv"
    )
    destination = Path(args.output)
    mh = manifest_hash(manifest)
    if (destination / "manifest.json").exists():
        if manifest_hash(json.loads((destination / "manifest.json").read_text())) != mh:
            raise RuntimeError(
                "Existing manifest differs. Choose a new output directory."
            )
    save_json(destination / "manifest.json", manifest)
    extractor = Features(device=args.device, cache_only=args.cache_only)
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": extractor.device,
        "torch": torch.__version__,
        "cuda_name": torch.cuda.get_device_name()
        if extractor.device.startswith("cuda")
        else None,
        "packages": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "scipy",
                "torchvision",
                "faiss-cpu",
                "scikit-learn",
                "opencv-python-headless",
            ]
        },
        "features": extractor.identity,
        "arguments": vars(args),
    }
    save_json(destination / "environment.json", environment)
    for shot in args.shots:
        for seed in args.seeds:
            for category in args.categories:
                for method in args.methods:
                    run_one(args, extractor, manifest, category, shot, seed, method)
    from .summarize import summarize

    summarize(destination)


if __name__ == "__main__":
    main()
