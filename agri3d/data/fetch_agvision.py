"""Fetch one Agriculture-Vision 2020 archive from the official public S3 bucket.

Licence: Agriculture-Vision Dataset Terms of Use (IntelinAir) - non-commercial research,
no redistribution. Data stays in the git-ignored data/raw/ folder.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "intelinair-data-releases"
PREFIX = "agriculture-vision/cvpr_paper_2020/Dataset/"
MAX_BYTES = 5 * 10**9  # ground rule 5: ask before anything larger
HERE = Path(__file__).resolve().parent


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download_resumable(s3, bucket: str, key: str, size: int, dest: Path) -> None:
    """Continue a partial download; only a complete file gets its final name."""
    part = dest.with_name(dest.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    if done < size:
        body = s3.get_object(Bucket=bucket, Key=key, Range=f"bytes={done}-")["Body"]
        with part.open("ab") as f:
            for chunk in body.iter_chunks(1 << 22):
                f.write(chunk)
    if part.stat().st_size != size:
        raise OSError(f"incomplete download: {part.stat().st_size} of {size} bytes; run again")
    part.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="data2019_miniscale.tar.gz")
    ap.add_argument("--out", type=Path, default=HERE / "raw")
    ap.add_argument(
        "--owner-approved-large", action="store_true", help="owner has approved this > 5 GB file"
    )
    args = ap.parse_args()
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))
    key = PREFIX + args.name
    size = s3.head_object(Bucket=BUCKET, Key=key)["ContentLength"]
    if size > MAX_BYTES and not args.owner_approved_large:
        raise SystemExit(f"{key} is {size / 1e9:.2f} GB > 5 GB; ask the owner first.")
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / args.name
    if not (dest.exists() and dest.stat().st_size == size):
        download_resumable(s3, BUCKET, key, size, dest)
    digest = sha256(dest)
    manifest = HERE / "MANIFEST.csv"
    new = not manifest.exists()
    with manifest.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(
                ["source", "s3_uri", "bytes", "sha256", "licence", "access_date", "citation"]
            )
        w.writerow(
            [
                "Agriculture-Vision (CVPR 2020)",
                f"s3://{BUCKET}/{key}",
                size,
                digest,
                "Agriculture-Vision Dataset Terms of Use (IntelinAir): non-commercial research only, no redistribution",
                dt.date.today().isoformat(),
                "Chiu et al., CVPR 2020, arXiv:2001.01306",
            ]
        )
    print(dest, size, digest)


if __name__ == "__main__":
    main()
