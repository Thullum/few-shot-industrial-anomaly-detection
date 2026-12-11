"""Safely download and prepare the official VisA 1cls split; preserve provenance."""

import argparse
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def download(url, dest):
    from industrial_ad.downloads import download as fetch

    fetch(url, dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    archive = ROOT / "data/downloads/VisA_20220922.tar"
    weights = ROOT / "weights/dinov2_vits14_pretrain.pth"
    if not args.skip_download:
        download(
            "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
            archive,
        )
        download(
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
            weights,
        )
    extraction = ROOT / "data/VisA"
    extraction.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for item in tar.getmembers():
            dest = (extraction / item.name).resolve()
            if (
                not dest.is_relative_to(extraction.resolve())
                or item.issym()
                or item.islnk()
            ):
                raise ValueError(f"Unsafe archive member: {item.name}")
        tar.extractall(extraction, filter="data")
    import sys

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "third_party/spot-diff/utils/prepare_data.py"),
            "--split-type",
            "1cls",
            "--data-folder",
            str(extraction),
            "--save-folder",
            str(ROOT / "data/VisA_pytorch"),
            "--split-file",
            str(ROOT / "third_party/spot-diff/split_csv/1cls.csv"),
        ],
        check=True,
    )
    from industrial_ad.protocol import digest_file, make_manifest, save_json

    save_json(
        ROOT / "data/provenance.json",
        {
            "source": "official AWS VisA_20220922.tar",
            "archive_sha256": digest_file(archive),
            "weights_sha256": digest_file(weights),
            "official_split_sha256": digest_file(
                ROOT / "third_party/spot-diff/split_csv/1cls.csv"
            ),
        },
    )
    save_json(
        ROOT / "data/manifest.json", make_manifest(ROOT / "data/VisA_pytorch/1cls")
    )


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT))
    main()
