import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from industrial_ad.metrics import PixelAUROC, threshold95
from industrial_ad.protocol import (
    make_manifest,
    CATEGORIES,
    SHOTS,
    SEEDS,
    validate_evaluation_manifest,
)
from PIL import Image


def test_disk_pixel_auc_matches_sklearn_with_ties_and_normal_images(tmp_path):
    metric = PixelAUROC(tmp_path / "pixels")
    scores = np.array([[0, 0.2, 0.2, 0.8], [0.1, 0.2, 0.9, 1]], np.float32)
    mask = np.array([[0, 1, 0, 1], [0, 1, 1, 0]], bool)
    metric.add(scores, mask)
    normal = np.array([[0.3, 0.2, 0.7, 0.8]], np.float32)
    metric.add(normal, np.zeros_like(normal, bool))
    y = np.r_[mask.ravel(), np.zeros(normal.size)]
    prediction = np.r_[scores.ravel(), normal.ravel()]
    assert metric.finish() == pytest.approx(roc_auc_score(y, prediction), abs=1e-15)
    assert not list((tmp_path / "pixels").glob("*.bin"))


def test_pixel_auc_ties_half_credit(tmp_path):
    metric = PixelAUROC(tmp_path)
    metric.add(np.ones((2, 2)), np.array([[0, 1], [0, 1]]))
    assert metric.finish() == 0.5


def test_radix_pixel_auc_handles_signed_scores_zeros_and_random_values(tmp_path):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(100, 100)).astype(np.float32)
    values.ravel()[::7] = 0
    values.ravel()[::13] = -0.0
    values.ravel()[::31] = -100
    labels = rng.integers(0, 2, size=values.shape).astype(bool)
    metric = PixelAUROC(tmp_path)
    for i in range(100):
        metric.add(values[i], labels[i])
    assert metric.finish() == pytest.approx(
        roc_auc_score(labels.ravel(), values.ravel()), abs=1e-15
    )


def test_calibration_is_exactly_held_out_twenty():
    assert threshold95(np.arange(20)) == pytest.approx(18.05)
    with pytest.raises(ValueError):
        threshold95(np.arange(19))


def test_evaluation_rejects_missing_or_moved_official_images(tmp_path):
    split = tmp_path / "1cls.csv"
    split.write_text(
        "object,split,label,image,mask\n"
        "candle,train,normal,candle/Normal/0000.JPG,\n"
        "candle,test,normal,candle/Normal/0001.JPG,\n"
        "candle,test,anomaly,candle/Anomaly/0010.JPG,candle/Masks/0010.png\n"
    )
    manifest = {
        "categories": {
            "candle": {
                "sha256": {
                    "candle/train/good/0000.JPG": "x",
                    "candle/test/good/0001.JPG": "y",
                    "candle/test/bad/0010.JPG": "z",
                    "candle/ground_truth/bad/0010.png": "m",
                }
            }
        }
    }
    validate_evaluation_manifest(manifest, split)
    files = manifest["categories"]["candle"]["sha256"]
    files["candle/train/good/0001.JPG"] = files.pop("candle/test/good/0001.JPG")
    with pytest.raises(ValueError, match="official 1cls split"):
        validate_evaluation_manifest(manifest, split)


def test_reference_manifest_excludes_calibration_and_is_deterministic(tmp_path):
    for category in CATEGORIES:
        for folder in ["train/good", "test/good", "test/bad", "ground_truth/bad"]:
            (tmp_path / category / folder).mkdir(parents=True)
        for i in range(50):
            # Each file is distinct so content fingerprints can detect changes.
            Image.new("RGB", (4, 4), (i, 0, 0)).save(
                tmp_path / category / f"train/good/{i:04}.png"
            )
        Image.new("RGB", (4, 4)).save(tmp_path / category / "test/good/normal.png")
        Image.new("RGB", (4, 4)).save(tmp_path / category / "test/bad/defect.png")
        Image.new("L", (4, 4), 255).save(
            tmp_path / category / "ground_truth/bad/defect.png"
        )
    a, b = make_manifest(tmp_path), make_manifest(tmp_path)
    assert a == b
    for category, c in a["categories"].items():
        assert len(c["calibration"]) == 20
        for shot in SHOTS:
            for seed in SEEDS:
                refs = c["references"][f"{shot}/{seed}"]
                assert len(refs) == shot
                assert set(refs).isdisjoint(c["calibration"])
        assert c["references"]["1/0"][0].endswith("/0020.png")
        assert c["references"]["8/2"][0].endswith("/0036.png")
