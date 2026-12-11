"""Import the pinned official repository without copying its scoring code."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "tmp/matplotlib").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp/matplotlib"))
sys.path.insert(0, str(ROOT / "third_party/AnomalyDINO"))
from src.backbones import DINOv2Wrapper  # noqa: E402
from src.utils import augment_image, dists2map, limit_cpu_threads  # noqa: E402
from src.post_eval import mean_top1p  # noqa: E402

__all__ = [
    "ROOT",
    "DINOv2Wrapper",
    "augment_image",
    "dists2map",
    "limit_cpu_threads",
    "mean_top1p",
]
