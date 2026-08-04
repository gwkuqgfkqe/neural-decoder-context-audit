"""Download the exact public DANDI assets used by the paper."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "data_manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_asset(path: Path, asset: dict[str, object]) -> None:
    expected_size = int(asset["size_bytes"])
    observed_size = path.stat().st_size
    if observed_size != expected_size:
        raise ValueError(
            f"Size mismatch for {path}: {observed_size} != {expected_size}"
        )
    expected_digest = str(asset["sha256"])
    observed_digest = _sha256(path)
    if observed_digest != expected_digest:
        raise ValueError(
            f"SHA-256 mismatch for {path}: "
            f"{observed_digest} != {expected_digest}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--group",
        choices=["all", "nlb", "link"],
        default="all",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print URLs and destinations without downloading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    groups = ["nlb", "link"] if args.group == "all" else [args.group]
    for group in groups:
        for asset in manifest[group]:
            url = (
                "https://api.dandiarchive.org/api/assets/"
                f"{asset['asset_id']}/download/"
            )
            destination = args.output / asset["output"]
            print(
                f"{url} -> {destination} "
                f"(sha256={asset['sha256']})",
                flush=True,
            )
            if args.dry_run:
                continue
            if destination.exists():
                _verify_asset(destination, asset)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(destination.suffix + ".part")
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "neural-evidence-reproduction/1.0"},
            )
            with urllib.request.urlopen(request) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            _verify_asset(partial, asset)
            partial.replace(destination)


if __name__ == "__main__":
    main()
