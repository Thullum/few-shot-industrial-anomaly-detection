import json
import numpy as np
from industrial_ad.protocol import CATEGORIES
from industrial_ad.summarize import summarize


def test_macro_average_weights_categories_equally_then_seeds(tmp_path):
    for c_index, c in enumerate(CATEGORIES):
        for seed in [0, 1, 2]:
            for method in ["template", "official", "medoid25"]:
                record = {
                    "category": c,
                    "shot": 1,
                    "seed": seed,
                    "method": method,
                    "image_auroc": 0.5 + 0.05 * c_index + 0.01 * seed,
                    "pixel_auroc": 0.9 + 0.001 * c_index,
                    "test_count": 1000 if c_index == 0 else 1,
                    "benchmark": None,
                }
                path = tmp_path / c / "1shot" / f"seed{seed}" / method / "metrics.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(record))
    result = summarize(tmp_path)
    row = next(x for x in result["summary"] if x["method"] == "official")
    assert row["complete"]
    assert np.isclose(row["image_auroc_mean"], 0.635)
    assert np.isclose(row["image_auroc_std"], np.std([0.625, 0.635, 0.645], ddof=0))
    assert result["finished_runs_with_pixel_metrics"] == 54
    assert not result["complete"]
    # Removing one category invalidates a headline average instead of changing
    # the scope silently to the remaining five categories.
    (tmp_path / CATEGORIES[-1] / "1shot/seed2/official/metrics.json").unlink()
    result = summarize(tmp_path)
    row = next(x for x in result["summary"] if x["method"] == "official")
    assert not row["complete"]
    assert row["image_auroc_mean"] is None
