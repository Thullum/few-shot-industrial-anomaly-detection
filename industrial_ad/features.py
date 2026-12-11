"""Frozen official DINOv2 wrapper, local weights, and content-addressed feature cache."""

import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from .official import DINOv2Wrapper, ROOT


class LocalDINO(DINOv2Wrapper):
    def load_model(self):
        # Avoid mutable torch.hub main branches and network access at inference time.
        import sys

        sys.path.insert(0, str(ROOT / "third_party/dinov2"))
        from dinov2.hub.backbones import dinov2_vits14

        model = dinov2_vits14(pretrained=False)
        weights = Path(
            os.environ.get("DINO_WEIGHTS", ROOT / "weights/dinov2_vits14_pretrain.pth")
        )
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        self.patch_size = model.patch_size
        self.transform = self._dino_transform()
        return model.to(self.device)


def choose_device(device="auto"):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Features:
    def __init__(
        self, device="auto", cache="cache/features", resolution=448, *, cache_only=False
    ):
        self.device = choose_device(device)
        if self.device.startswith("cuda"):
            torch.cuda.set_device(self.device)
        self.model = LocalDINO(
            "dinov2_vits14", self.device, smaller_edge_size=resolution
        )
        self.cache = Path(cache) if cache else None
        self.cache_only = cache_only
        self.resolution = resolution
        from .protocol import digest_file

        self.identity = {
            "resolution": resolution,
            "weights": digest_file(
                Path(
                    os.environ.get(
                        "DINO_WEIGHTS", ROOT / "weights/dinov2_vits14_pretrain.pth"
                    )
                )
            ),
            "model": "dinov2_vits14",
            "cache_version": 1,
        }
        self.hits = self.misses = 0

    def get(self, rgb, use_cache=True):

        h = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode())
        h.update(str(rgb.shape).encode())
        h.update(np.ascontiguousarray(rgb).tobytes())
        key = h.hexdigest()
        path = self.cache / key[:2] / (key + ".npz") if self.cache else None
        if use_cache and path and path.exists():
            self.hits += 1
            with np.load(path, allow_pickle=False) as f:
                return f["features"].copy(), tuple(f["grid"]), f["mask"].copy()
        if self.cache_only:
            raise FileNotFoundError(f"Required cached features are unavailable: {path}")
        self.misses += 1
        tensor, grid = self.model.prepare_image(rgb)
        features = self.model.extract_features(tensor)
        # The official PCA uses randomized SVD. Fix its RNG per image, then reuse
        # the very same mask for the unchanged and compressed methods.
        old_state = np.random.get_state()
        np.random.seed(int(key[:8], 16))
        try:
            mask = self.model.compute_background_mask(
                features, grid, threshold=10, masking_type=True
            )
        finally:
            np.random.set_state(old_state)
        if use_cache and path:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(temp, features=features.astype(np.float32), grid=grid, mask=mask)
            temp.replace(path)
        return features, grid, mask

    def synchronize(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()
