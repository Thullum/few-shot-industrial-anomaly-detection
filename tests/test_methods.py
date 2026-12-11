import cv2
import numpy as np

from industrial_ad.methods import (
    align_template_translation,
    greedy_coreset_indices,
    normalize,
    quarter_bank_size,
    spatial_medoids,
    template_postprocess,
    tile_coreset,
)
from industrial_ad.official import mean_top1p


def test_template_alignment_corrects_small_translation_and_handles_flat_template():
    query = np.zeros((224, 224, 3), dtype=np.float32)
    query[42:94, 30:105] = [0.6, 0.3, 0.7]
    query[101:140, 140:180] = [0.1, 0.8, 0.5]
    warp = np.float32([[1, 0, 8], [0, 1, -6]])
    template = cv2.warpAffine(query, warp, (224, 224))
    aligned = align_template_translation(query, template)
    assert np.abs(query - aligned).mean() < 0.001
    flat = np.zeros_like(query)
    np.testing.assert_array_equal(align_template_translation(query, flat), flat)


def test_medoid_subset_budget_and_unit_norm_with_odd_grid():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(15, 7)).astype(np.float32)
    small = spatial_medoids(x, (3, 5))
    original = normalize(x)
    assert small.shape == (6, 7)
    np.testing.assert_allclose(np.linalg.norm(small, axis=1), 1, atol=1e-6)
    for patch in small:
        assert np.min(np.linalg.norm(original - patch, axis=1)) < 1e-6


def test_identity_compression_leaves_features_unchanged():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(12, 8)).astype(np.float32)
    np.testing.assert_array_equal(spatial_medoids(x, (3, 4), (1, 1)), normalize(x))


def test_greedy_coreset_uses_farthest_patch_and_matches_odd_grid_budget():
    features = np.array([[1, 0], [1, 0], [-1, 0], [0, 1], [0, 1], [1, 0]])
    budget = quarter_bank_size((1, 6))
    selected = greedy_coreset_indices(features, budget)
    np.testing.assert_array_equal(selected, [0, 2, 3])
    assert len(selected) == len(spatial_medoids(features, (1, 6)))


def test_tiled_greedy_uses_the_same_budget_including_partial_edge_tiles():
    rng = np.random.default_rng(24)
    grid = (5, 7)
    patches = rng.normal(size=(*grid, 8)).astype(np.float32)
    selected = tile_coreset(patches.reshape(-1, 8), grid)
    assert len(selected) == quarter_bank_size(grid)
    for y, x in [(0, 0), (0, 4), (4, 0), (4, 4)]:
        tile = patches[y : y + 4, x : x + 4]
        vectors = tile.reshape(-1, 8)
        matches = (selected[:, None, :] == vectors[None, :, :]).all(axis=2)
        assert matches.sum() == quarter_bank_size(tile.shape[:2])
    np.testing.assert_array_equal(selected, tile_coreset(patches.reshape(-1, 8), grid))


def test_rgb_window_score_excludes_padded_borders():
    from scripts.compare_rgb_pooling import strongest_window

    values = np.random.default_rng(9).random((17, 19)).astype(np.float32)
    expected = max(
        values[y : y + 14, x : x + 14].mean(dtype=np.float64)
        for y in range(4)
        for x in range(6)
    )
    np.testing.assert_allclose(strongest_window(values), expected, atol=1e-10, rtol=0)


def test_subset_cannot_reduce_raw_nearest_neighbor_distance():
    import faiss

    rng = np.random.default_rng(7)
    x = normalize(rng.normal(size=(64, 8)))
    q = normalize(rng.normal(size=(20, 8)))
    small = spatial_medoids(x, (8, 8))
    a, b = faiss.IndexFlatL2(8), faiss.IndexFlatL2(8)
    a.add(x)
    b.add(small)
    da, db = a.search(q, 1)[0], b.search(q, 1)[0]
    assert np.all(db >= da - 1e-6)


def test_image_score_uses_official_floor_top_one_percent():
    x = np.arange(150, dtype=float)
    assert mean_top1p(x) == 149  # floor(1.5) = 1, not ceil
    assert mean_top1p(np.arange(200, dtype=float)) == 198.5


def test_fixed_morphology_removes_isolated_response_but_keeps_broad_region():
    x = np.zeros((16, 16), np.float32)
    x[1, 1] = 1
    x[7:12, 7:12] = 0.8
    y = template_postprocess(x)
    assert y[1, 1] == 0
    np.testing.assert_array_equal(y[7:12, 7:12], x[7:12, 7:12])
    np.testing.assert_array_equal(template_postprocess(x, False), x)
