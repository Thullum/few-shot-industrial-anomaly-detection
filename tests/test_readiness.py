import json
from industrial_ad.protocol import CATEGORIES
from industrial_ad.readiness import exact_cuda_benchmark
from industrial_ad.run import METHOD_VERSIONS


def test_sampled_mps_and_incomplete_cuda_do_not_satisfy_peak_requirement(tmp_path):
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    rows = [
        {
            "category": c,
            "method": m,
            "benchmark": {
                "peak_cuda_allocated_bytes": 1234,
                "images": 20,
                "feature_cache": False,
                "device": "cuda:0",
                "method_version": METHOD_VERSIONS[m],
            },
        }
        for c in CATEGORIES
        for m in ["template", "official", "medoid25"]
    ]
    record = {"shot": 4, "seed": 0, "records": rows}
    path = folder / "cuda_0.json"
    path.write_text(json.dumps(record))
    assert exact_cuda_benchmark(tmp_path) is not None
    rows[0]["benchmark"]["device"] = "mps"
    rows[0]["benchmark"]["peak_cuda_allocated_bytes"] = None
    rows[0]["benchmark"]["mps_memory"] = {"sampled_peak_mps_tensor_bytes": 1234}
    path.write_text(json.dumps(record))
    assert exact_cuda_benchmark(tmp_path) is None
    rows.pop(0)
    path.write_text(json.dumps(record))
    assert exact_cuda_benchmark(tmp_path) is None
