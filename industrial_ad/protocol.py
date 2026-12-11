"""The split and reference manifest is shared by every method."""

from pathlib import Path
import hashlib
import json
import csv

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_manifest(root, categories=CATEGORIES):
    root = Path(root).resolve()
    manifest = {
        "version": 1,
        "resolution": 448,
        "preprocess": "agnostic",
        "selection": "official sorted contiguous seed slices after excluding calibration",
        "categories": {},
    }
    for category in categories:
        train = images(root / category / "train/good")
        if len(train) < 44:
            raise ValueError(
                f"{category}: need at least 44 normal training images (20 + 3*8)."
            )
        calibration, eligible = train[:20], train[20:]
        references = {}
        for shot in SHOTS:
            for seed in SEEDS:
                selected = eligible[seed * shot : (seed + 1) * shot]
                references[f"{shot}/{seed}"] = [
                    p.relative_to(root).as_posix() for p in selected
                ]
        test = images(root / category / "test/good") + images(
            root / category / "test/bad"
        )
        masks = {
            p.relative_to(root).as_posix(): (
                root / category / "ground_truth/bad" / (p.stem + ".png")
            )
            .relative_to(root)
            .as_posix()
            for p in test
            if p.parent.name == "bad"
        }
        for path in masks.values():
            if not (root / path).is_file():
                raise FileNotFoundError(root / path)
        all_paths = sorted(
            set(calibration + eligible + test + [root / p for p in masks.values()])
        )
        # Hash every input once, including labels, so resuming after a dataset change is rejected.
        hashes = {p.relative_to(root).as_posix(): digest_file(p) for p in all_paths}
        manifest["categories"][category] = {
            "calibration": [p.relative_to(root).as_posix() for p in calibration],
            "references": references,
            "test": [p.relative_to(root).as_posix() for p in test],
            "masks": masks,
            "sha256": hashes,
            "train_count": len(train),
            "test_good_count": sum(p.parent.name == "good" for p in test),
            "test_bad_count": sum(p.parent.name == "bad" for p in test),
        }
    return manifest


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def manifest_hash(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def validate_evaluation_manifest(manifest, split_csv):
    """Require the full official split for metrics, while allowing demo subsets."""
    expected = {c: set() for c in CATEGORIES}
    with open(split_csv, newline="") as stream:
        for row in csv.DictReader(stream):
            category = row["object"]
            if category not in expected:
                continue
            label = "good" if row["label"] == "normal" else "bad"
            expected[category].add(
                f"{category}/{row['split']}/{label}/{Path(row['image']).name}"
            )
    for category, spec in manifest["categories"].items():
        actual = {p for p in spec["sha256"] if "/train/" in p or "/test/" in p}
        if actual != expected[category]:
            raise ValueError(
                f"{category}: evaluation requires every image in the official 1cls split. "
                "The packaged demo subset supports inspection only; prepare the complete VisA archive for metrics."
            )
