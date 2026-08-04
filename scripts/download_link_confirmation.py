"""Download and checksum the frozen primary analysis LINK confirmation assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT / "outputs" / "primary_analysis" / "link_confirmation_manifest.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(
    record: dict[str, object], root: Path, ca_bundle: Path | None = None
) -> Path:
    destination = root / str(record["output"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != int(record["size_bytes"]):
            raise ValueError(f"Size mismatch: {destination}")
        if _sha256(destination) != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {destination}")
        return destination
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        str(record["download_url"]),
        headers={"User-Agent": "neural-evidence-reproduction/1.0"},
    )
    context = (
        ssl.create_default_context(cafile=str(ca_bundle))
        if ca_bundle is not None
        else None
    )
    with urllib.request.urlopen(request, timeout=300, context=context) as response:
        with partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    if partial.stat().st_size != int(record["size_bytes"]):
        raise ValueError(f"Size mismatch: {partial}")
    if _sha256(partial) != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {partial}")
    partial.replace(destination)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--ca-bundle",
        type=Path,
        help="Optional PEM certificate bundle for verified HTTPS downloads.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = manifest["selected"]
    if args.dry_run:
        for record in records:
            print(f"{record['download_url']} -> {args.output / record['output']}")
        return
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_download, record, args.output, args.ca_bundle): record
            for record in records
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            path = future.result()
            print(f"verified {completed}/{len(futures)} {path}", flush=True)


if __name__ == "__main__":
    main()
