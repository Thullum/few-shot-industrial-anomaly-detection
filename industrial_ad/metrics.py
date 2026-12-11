"""Exact all-pixel AUROC with disk-backed negative scores, no per-image rescaling."""

from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score


class PixelAUROC:
    """Mann-Whitney AUROC, including half-credit for tied scores.

    Build an exact two-level radix CDF of positive float32 values and stream
    negative pixels from disk. Every native-resolution pixel is included. Values
    are stored as float32; no histogram binning or pixel subsampling is used.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.neg_path = self.folder / "negative.bin"
        self.pos_path = self.folder / "positive.bin"
        self.neg = open(self.neg_path, "wb")
        self.pos = open(self.pos_path, "wb")
        self.nneg = self.npos = 0

    def add(self, score, mask):
        score = np.asarray(score, np.float32)
        mask = np.asarray(mask, bool)
        if score.shape != mask.shape or not np.isfinite(score).all():
            raise ValueError("Invalid anomaly map or mask.")
        positives, negatives = score[mask], score[~mask]
        positives.tofile(self.pos)
        negatives.tofile(self.neg)
        self.npos += len(positives)
        self.nneg += len(negatives)

    def finish(self):
        self.neg.close()
        self.pos.close()
        if not self.npos or not self.nneg:
            raise ValueError("AUROC needs both positive and negative pixels.")
        negative = np.memmap(
            self.neg_path, dtype="float32", mode="r", shape=(self.nneg,)
        )
        positive = np.fromfile(self.pos_path, dtype="float32")

        # IEEE float32 has a finite, ordered bit representation. A radix lookup
        # gives exact ranks without sorting hundreds of millions of background
        # pixels or quantizing scores. Negative float values are supported too.
        def ordered_codes(values):
            bits = np.asarray(values, np.float32).view(np.uint32)
            # Canonicalize -0.0, which compares equal to +0.0.
            bits = np.where((bits & 0x7FFFFFFF) == 0, np.uint32(0), bits).astype(
                np.uint32
            )
            return np.where(
                bits & 0x80000000, ~bits, bits ^ np.uint32(0x80000000)
            ).astype(np.uint32)

        codes, counts = np.unique(ordered_codes(positive), return_counts=True)
        low_bits = 10
        low_size = 1 << low_bits
        high_size = 1 << (32 - low_bits)
        high = codes >> low_bits
        occupied = np.unique(high)
        high_counts = np.bincount(
            high.astype(np.int64), weights=counts, minlength=high_size
        ).astype(np.int64)
        before = np.cumsum(high_counts) - high_counts
        lookup = np.full(high_size, -1, np.int32)
        lookup[occupied] = np.arange(len(occupied))
        # Sparse high words, dense low words: 4 KiB per occupied high word.
        # A conservative fallback bounds memory for unusually broad values.
        if len(occupied) <= 131072 and self.npos < 1000000000:
            lut = np.zeros((len(occupied), low_size), dtype=np.int32)
            row, col = lookup[high], (codes & (low_size - 1)).astype(np.int64)
            lut[row, col] = counts
            np.cumsum(lut, axis=1, dtype=np.int32, out=lut)
            lut *= 2
            lut[row, col] -= counts.astype(np.int32)
        else:
            lut = None
            positive.sort()
        wins = 0.0
        for start in range(0, self.nneg, 1000000):
            n = negative[start : start + 1000000]
            if lut is None:
                left = np.searchsorted(positive, n, side="left")
                right = np.searchsorted(positive, n, side="right")
                rank2 = left + right
            else:
                bits = ordered_codes(n)
                hi = bits >> low_bits
                rows = lookup[hi]
                rank2 = 2 * before[hi]
                inside = rows >= 0
                rank2[inside] += lut[
                    rows[inside], (bits[inside] & (low_size - 1)).astype(np.int64)
                ]
            wins += np.sum(self.npos - 0.5 * rank2)
        value = float(wins / (self.npos * self.nneg))
        del positive, negative
        self.neg_path.unlink()
        self.pos_path.unlink()
        return value


def threshold95(scores):
    if len(scores) != 20:
        raise ValueError("Exactly 20 held-out normal calibration images are required.")
    return float(np.quantile(scores, 0.95, method="linear"))


def image_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    decisions = scores > threshold
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "test_fpr_at_calibrated_threshold": float(decisions[labels == 0].mean()),
        "test_fnr_at_calibrated_threshold": float((~decisions[labels == 1]).mean()),
    }
