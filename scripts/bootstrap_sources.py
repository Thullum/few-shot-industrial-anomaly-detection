"""Restore exact upstream revisions when the project is cloned without vendors."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for name, spec in json.loads((ROOT / "third_party/sources.json").read_text()).items():
    if name == "cvpr-author-kit":
        continue  # Report style is already included under report/.
    target = ROOT / "third_party" / name
    if not (target / ".git").exists():
        if target.exists() and any(target.iterdir()):
            print(f"Using bundled source: {name} ({spec['commit']})")
            continue
        subprocess.run(["git", "clone", spec["url"], str(target)], check=True)
    subprocess.run(
        ["git", "-C", str(target), "checkout", "--detach", spec["commit"]], check=True
    )
