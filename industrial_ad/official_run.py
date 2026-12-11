"""Execute the official detection function on an explicit reference view.

The vendored source stays unmodified. Only model loading/caching, input file
selection, and device synchronization are adapted by this project.
"""

from contextlib import nullcontext
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
from .official import ROOT
from src.detection import run_anomaly_detection


class ReplayModel:
    def __init__(self, extractor):
        self.extractor = extractor

    def prepare_image(self, rgb):
        _, grid = self.extractor.model.prepare_image(rgb)
        return rgb, grid

    def extract_features(self, rgb):
        self.last, _, self.mask = self.extractor.get(rgb)
        return self.last.copy()

    def compute_background_mask(self, features, grid, threshold=10, masking_type=False):
        return self.mask.copy() if masking_type else np.ones(len(features), bool)


def run_official(extractor, root, category, references, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    # Official selection uses sorted slices. A temporary view contains exactly
    # the required files, so calibration images can never enter its bank.
    with tempfile.TemporaryDirectory(
        prefix="official-view-", dir=ROOT / "tmp"
    ) as directory:
        view = Path(directory)
        train = view / category / "train/good"
        train.mkdir(parents=True)
        for p in references:
            (train / Path(p).name).symlink_to(Path(p).resolve())
        (view / category / "test").symlink_to(
            root / category / "test", target_is_directory=True
        )
        # The upstream function has an unconditional CUDA synchronization.
        # Redirect it to the equivalent local device operation on CPU/MPS.
        context = (
            nullcontext()
            if extractor.device.startswith("cuda")
            else patch("src.detection.torch.cuda.synchronize", extractor.synchronize)
        )
        with context:
            scores, build_time, times = run_anomaly_detection(
                ReplayModel(extractor),
                category,
                str(view),
                len(references),
                {category: ["bad"]},
                str(out),
                save_examples=False,
                masking=True,
                mask_ref_images=False,
                rotation=True,
                knn_metric="L2_normalized",
                knn_neighbors=1,
                faiss_on_cpu=True,
                seed=0,
                save_patch_dists=True,
                save_tiffs=False,
            )
    return scores, build_time, times
