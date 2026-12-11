"""Evidence checks shared by the report and release checker."""

import json
from pathlib import Path
from .protocol import CATEGORIES
from .run import METHOD_VERSIONS


def exact_cuda_benchmark(results):
    expected = {
        (c, m) for c in CATEGORIES for m in ["template", "official", "medoid25"]
    }
    for p in sorted((Path(results) / "benchmarks").glob("cuda*.json")):
        payload = json.loads(p.read_text())
        rows = payload.get("records", [])
        if payload.get("shot") != 4 or payload.get("seed") != 0 or len(rows) != 18:
            continue
        if {(r["category"], r["method"]) for r in rows} != expected:
            continue
        if all(
            r["benchmark"].get("peak_cuda_allocated_bytes") is not None
            and r["benchmark"].get("images", 0) >= 20
            and r["benchmark"].get("feature_cache") is False
            and r["benchmark"].get("device", "").startswith("cuda")
            and r["benchmark"].get("method_version") == METHOD_VERSIONS[r["method"]]
            for r in rows
        ):
            return payload
    return None
