"""Re-measure a matched setting after the experiment matrix has finished."""

import argparse
import json
import platform
from pathlib import Path
import sys
import threading
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from industrial_ad.features import Features
from industrial_ad.methods import make_detector, read_rgb
from industrial_ad.official import limit_cpu_threads
from industrial_ad.protocol import CATEGORIES, save_json
from industrial_ad.run import benchmark, METHOD_VERSIONS


def mps_sampled_peak(detector, extractor, path):
    """A sampled maximum is a lower bound, not an allocator-reported exact peak."""
    stop = threading.Event()
    values = []

    def sample():
        while not stop.is_set():
            values.append(
                (
                    torch.mps.current_allocated_memory(),
                    torch.mps.driver_allocated_memory(),
                )
            )
            stop.wait(0.005)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        for _ in range(5):
            detector.predict(read_rgb(path), use_cache=False)
            extractor.synchronize()
    finally:
        stop.set()
        worker.join()
    return {
        "sampled_peak_mps_tensor_bytes": max(x[0] for x in values),
        "sampled_peak_mps_driver_bytes": max(x[1] for x in values),
        "sampling_interval_seconds": 0.005,
        "samples": len(values),
        "interpretation": "sampled maximum over 5 forwards, lower bound on true peak; encoder resident in every method",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/main")
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    p.add_argument("--device", default="auto")
    p.add_argument("--shot", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--images", type=int, default=20)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(METHOD_VERSIONS),
        default=["template", "official", "medoid25"],
    )
    p.add_argument(
        "--output",
        help="Separate benchmark JSON; defaults to results/benchmarks/<device>.json",
    )
    p.add_argument(
        "--update-results",
        action="store_true",
        help="Explicitly replace per-run benchmark fields",
    )
    a = p.parse_args()
    limit_cpu_threads(1 if platform.system() == "Darwin" else 4)
    results = Path(a.results)
    root = Path(a.data_root).resolve()
    manifest = json.loads((results / "manifest.json").read_text())
    features = Features(a.device)
    all_records = []
    for c in CATEGORIES:
        spec = manifest["categories"][c]
        refs = [root / p for p in spec["references"][f"{a.shot}/{a.seed}"]]
        paths = [root / p for p in spec["test"]]
        for method in dict.fromkeys(a.methods):
            dest = (
                results
                / c
                / f"{a.shot}shot"
                / f"seed{a.seed}"
                / method
                / "metrics.json"
            )
            if not dest.exists():
                continue
            d = make_detector(features, refs, method, a.seed)
            record = json.loads(dest.read_text())
            record["benchmark"] = benchmark(d, features, paths, a.images)
            if features.device == "mps":
                record["benchmark"]["mps_memory"] = mps_sampled_peak(
                    d, features, paths[0]
                )
            record["benchmark"]["measurement_session"] = (
                "separate matched benchmark after main evaluation"
            )
            record["benchmark"]["method_version"] = METHOD_VERSIONS[method]
            all_records.append(
                {
                    "category": c,
                    "shot": a.shot,
                    "seed": a.seed,
                    "method": method,
                    "bank_vector_bytes": d.memory_bytes,
                    "benchmark": record["benchmark"],
                }
            )
            if a.update_results:
                save_json(dest, record)
            print(c, method, record["benchmark"], flush=True)
            del d
    target = (
        Path(a.output)
        if a.output
        else results / "benchmarks" / (features.device.replace(":", "_") + ".json")
    )
    save_json(
        target,
        {
            "device": features.device,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "shot": a.shot,
            "seed": a.seed,
            "records": all_records,
            "gpu_memory_kind": "allocator-reported peak tensor allocation"
            if features.device.startswith("cuda")
            else "sampled MPS allocation lower bound"
            if features.device == "mps"
            else "CPU; GPU measurement unavailable",
        },
    )


if __name__ == "__main__":
    main()
