"""Single main-thread prediction worker used by the local demo."""

import argparse
import json
from pathlib import Path
import platform
from PIL import Image
from .demo import Inspector
from .methods import read_rgb
from .official import limit_cpu_threads


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    p.add_argument("--device", default="auto")
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--category", required=True)
    p.add_argument("--shot", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--method", default="medoid25")
    a = p.parse_args()
    limit_cpu_threads(1 if platform.system() == "Darwin" else 4)
    inspector = Inspector(a.data_root, a.device)
    score, decision, heat, merged, details = inspector.inspect(
        read_rgb(a.image), a.category, a.shot, a.seed, a.method
    )
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat).save(out / "heatmap.png")
    Image.fromarray(merged).save(out / "overlay.png")
    (out / "prediction.json").write_text(
        json.dumps({"score": score, "decision": decision, "details": details}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
