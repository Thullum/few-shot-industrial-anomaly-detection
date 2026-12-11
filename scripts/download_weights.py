"""Download the original public DINOv2 ViT-S/14 checkpoint for the demo."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from industrial_ad.downloads import download

target = root / "weights/dinov2_vits14_pretrain.pth"
target.parent.mkdir(parents=True, exist_ok=True)
download(
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    target,
)
print(target)
