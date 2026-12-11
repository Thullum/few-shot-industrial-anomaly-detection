"""Required RGB baseline and official AnomalyDINO with one memory intervention."""

import cv2
import faiss
import numpy as np
from scipy.ndimage import gaussian_filter

from .official import augment_image, dists2map, mean_top1p


def read_rgb(path):
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)


def normalize(x):
    x = np.ascontiguousarray(x, dtype=np.float32).copy()
    faiss.normalize_L2(x)
    return x


def spatial_medoids(features, grid, block=(2, 2)):
    """One actual normalized patch closest to the mean of each local block.

    This is a restricted block medoid (squared Euclidean metric), not global
    k-means and not an exact global coreset. The returned bank is a subset.
    """
    h, w = grid
    x = normalize(features).reshape(h, w, -1)
    selected = []
    for y in range(0, h, block[0]):
        for z in range(0, w, block[1]):
            cell = x[y : y + block[0], z : z + block[1]].reshape(-1, x.shape[-1])
            i = np.sum((cell - cell.mean(axis=0)) ** 2, axis=1).argmin()
            selected.append(cell[i])
    return np.ascontiguousarray(selected, dtype=np.float32)


def quarter_bank_size(grid):
    height, width = grid
    return ((height + 1) // 2) * ((width + 1) // 2)


def greedy_coreset_indices(features, count):
    """Select a farthest-first subset of one view using normalized patch distance."""
    unit = normalize(features)
    distances = 1 - unit @ unit.T
    # Begin with a representative patch, then cover the farthest remaining patch.
    next_index = int(distances.mean(axis=1).argmin())
    nearest = np.full(len(unit), np.inf, dtype=np.float32)
    selected = np.empty(count, dtype=np.intp)
    for i in range(count):
        selected[i] = next_index
        np.minimum(nearest, distances[next_index], out=nearest)
        nearest[next_index] = -np.inf
        next_index = int(nearest.argmax())
    return selected


def tile_coreset(features, grid):
    """Use the quarter-bank budget of each 4 x 4 tile for local coverage."""
    height, width = grid
    patches = features.reshape(height, width, -1)
    selected = []
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            tile = patches[y : y + 4, x : x + 4]
            budget = quarter_bank_size(tile.shape[:2])
            vectors = tile.reshape(-1, features.shape[1])
            selected.append(vectors[greedy_coreset_indices(vectors, budget)])
    return np.concatenate(selected)


class DinoDetector:
    def __init__(self, extractor, references, method="official", seed=0):
        self.extractor, self.method = extractor, method
        banks = []
        self.full_count = 0
        rng = np.random.default_rng(seed)
        for reference in references:
            # Official agnostic: eight full-image rotations, unmasked memory.
            for rgb in augment_image(read_rgb(reference)):
                features, grid, _ = extractor.get(rgb)
                self.full_count += len(features)
                if method == "medoid25":
                    features = spatial_medoids(features, grid, (2, 2))
                elif method == "medoid50":
                    features = spatial_medoids(features, grid, (1, 2))
                elif method == "random25":
                    n = quarter_bank_size(grid)
                    features = features[rng.choice(len(features), n, replace=False)]
                elif method == "coreset25":
                    indices = greedy_coreset_indices(features, quarter_bank_size(grid))
                    features = features[indices]
                elif method == "tile25":
                    features = tile_coreset(features, grid)
                elif method != "official":
                    raise ValueError(method)
                banks.append(normalize(features))
        self.bank = np.concatenate(banks)
        self.index = faiss.IndexFlatL2(self.bank.shape[1])
        self.index.add(self.bank)

    def predict(self, rgb, use_cache=True):
        features, grid, mask = self.extractor.get(rgb, use_cache=use_cache)
        out = np.zeros(len(features), dtype=np.float64)
        if mask.any():
            distances, _ = self.index.search(normalize(features[mask]), 1)
            # Official uses normalized squared L2 / 2 = 1 - cosine similarity.
            out[mask] = distances[:, 0] / 2
        patch_map = out.reshape(grid)
        return float(mean_top1p(out)), patch_map

    @property
    def memory_bytes(self):
        # Both the NumPy export bank and FAISS store a copy in this implementation.
        return int(self.bank.nbytes)


def template_postprocess(anomaly, morphology=True):
    """Fixed grayscale opening then closing; no test-dependent kernel selection."""
    if not morphology:
        return anomaly
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(
        cv2.morphologyEx(anomaly, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel
    )


def align_template_translation(query, template):
    """Align the selected template using a bounded grayscale ECC translation."""
    height, width = query.shape[:2]
    scale = 112 / min(height, width)
    size = (round(width * scale), round(height * scale))
    query_gray = cv2.cvtColor(
        cv2.resize(query, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
    )
    template_gray = cv2.cvtColor(
        cv2.resize(template, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
    )
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 1e-4)
    try:
        _, warp = cv2.findTransformECC(
            query_gray,
            template_gray,
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_TRANSLATION,
            criteria,
        )
    except cv2.error:
        return template
    shift = warp[:, 2]
    if not np.isfinite(shift).all() or np.any(np.abs(shift) > 0.05 * np.asarray(size)):
        return template
    shift *= (width / size[0], height / size[1])
    # Pixels outside the overlap keep the original template values.
    return cv2.warpAffine(
        template,
        warp,
        (width, height),
        dst=template.copy(),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_TRANSPARENT,
    )


class TemplateDetector:
    def __init__(self, extractor, references, morphology=True, align=False):
        self.extractor = extractor
        self.morphology = morphology
        self.align = align
        self.templates = []
        for p in references:
            for rgb in augment_image(read_rgb(p)):
                self.templates.append(self.prepare(rgb))
        self.memory_bytes = sum(x.nbytes for x in self.templates)

    def prepare(self, rgb):
        # Reuse the official bicubic resize and top-left crop to patch multiples.
        tensor, _ = self.extractor.model.prepare_image(rgb)
        x = tensor.numpy().transpose(1, 2, 0)
        return np.clip(
            x * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1
        ).astype("float32")

    def predict(self, rgb, use_cache=True):
        query = self.prepare(rgb)
        best, best_mean = None, float("inf")
        best_template = None
        for template in self.templates:
            if template.shape != query.shape:
                # VisA category shapes are normally fixed; aspect-ratio changes
                # require a declared resampling rather than a broadcast error.
                template = cv2.resize(
                    template,
                    (query.shape[1], query.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            diff = np.abs(query - template).mean(axis=2)
            if diff.mean() < best_mean:
                best, best_mean = diff, float(diff.mean())
                best_template = template
        if self.align:
            aligned = align_template_translation(query, best_template)
            best = np.abs(query - aligned).mean(axis=2)
        anomaly = gaussian_filter(best, sigma=1)
        anomaly = template_postprocess(anomaly, self.morphology)
        return float(mean_top1p(anomaly.ravel())), anomaly


def make_detector(extractor, references, method, seed=0):
    return (
        TemplateDetector(
            extractor,
            references,
            morphology=method != "template_raw",
            align=method == "template_aligned",
        )
        if method in {"template", "template_raw", "template_aligned"}
        else DinoDetector(extractor, references, method, seed)
    )


def full_map(anomaly, shape):
    # Same resize and Gaussian sigma=4 at original image resolution for all methods.
    return dists2map(anomaly, shape).astype(np.float32)
