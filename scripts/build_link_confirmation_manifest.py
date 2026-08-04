"""Freeze a deterministic untouched LINK confirmation-session manifest.

Only official DANDI metadata are inspected. Neural and behavioral arrays are
not downloaded or opened during selection.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from neural_evidence.serialization import write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "primary_analysis"
DATA_MANIFEST = ROOT / "data" / "data_manifest.json"
VERSION = "0.251023.2336"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-list",
        type=Path,
        required=True,
        help="Path to the exported DANDI asset listing JSON.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def _fetch_metadata(asset_id: str, cache: Path) -> dict[str, object]:
    destination = cache / f"{asset_id}.json"
    if not destination.exists():
        url = (
            "https://api.dandiarchive.org/api/dandisets/001201/versions/"
            f"{VERSION}/assets/{asset_id}/"
        )
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "neural-evidence-reproduction/1.0"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
        write_json(destination, payload)
    return json.loads(destination.read_text(encoding="utf-8"))


def _task(metadata: dict[str, object]) -> str:
    for activity in metadata.get("wasGeneratedBy", []):
        description = str(activity.get("description", ""))
        match = re.search(r"target style\s+(CO|RD)", description)
        if match:
            return match.group(1)
    raise ValueError(f"No target style in metadata for {metadata['identifier']}")


def _date(path: str) -> str:
    match = re.search(r"ses-(\d{8})", path)
    if not match:
        raise ValueError(f"No session date in {path}")
    value = match.group(1)
    return f"{value[:4]}-{value[4:6]}-{value[6:]}"


def _interior_ranks(n_items: int, n_select: int = 10) -> list[int]:
    ranks: list[int] = []
    for index in range(1, n_select + 1):
        raw = Decimal(index) * Decimal(n_items - 1) / Decimal(n_select + 1)
        rank = int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        if rank in ranks:
            raise ValueError("Quantile rule produced duplicate ranks")
        ranks.append(rank)
    return ranks


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "link_asset_metadata"
    cache.mkdir(parents=True, exist_ok=True)
    listing = json.loads(args.asset_list.read_text(encoding="utf-8"))
    assets = listing["results"]
    if listing["count"] != 312 or len(assets) != 312:
        raise ValueError("Expected exactly 312 LINK assets")
    metadata_by_id: dict[str, dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_fetch_metadata, asset["asset_id"], cache): asset[
                "asset_id"
            ]
            for asset in assets
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            asset_id = futures[future]
            metadata_by_id[asset_id] = future.result()
            if completed % 25 == 0 or completed == len(futures):
                print(f"metadata {completed}/{len(futures)}", flush=True)

    frozen = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    excluded_ids = {row["asset_id"] for row in frozen["link"]}
    records: list[dict[str, object]] = []
    for asset in assets:
        asset_id = asset["asset_id"]
        metadata = metadata_by_id[asset_id]
        sha256 = metadata["digest"]["dandi:sha2-256"]
        content_urls = metadata["contentUrl"]
        download_url = next(
            url for url in content_urls if "api.dandiarchive.org" in url
        )
        records.append(
            {
                "asset_id": asset_id,
                "path": asset["path"],
                "date": _date(asset["path"]),
                "task": _task(metadata),
                "size_bytes": asset["size"],
                "sha256": sha256,
                "download_url": download_url,
                "excluded_frozen_v05": asset_id in excluded_ids,
            }
        )

    selected: list[dict[str, object]] = []
    population_counts: dict[str, int] = {}
    selected_ranks: dict[str, list[int]] = {}
    for task in ("CO", "RD"):
        eligible = sorted(
            (
                record
                for record in records
                if record["task"] == task
                and not record["excluded_frozen_v05"]
            ),
            key=lambda record: (record["date"], record["asset_id"]),
        )
        ranks = _interior_ranks(len(eligible))
        population_counts[task] = len(eligible)
        selected_ranks[task] = ranks
        for rank in ranks:
            record = dict(eligible[rank])
            record["eligible_rank_zero_based"] = rank
            record["selection_quantile"] = f"{len(selected) % 10 + 1}/11"
            record["output"] = f"link_confirmation/{Path(record['path']).name}"
            selected.append(record)

    payload = {
        "schema_version": "1.0",
        "dandiset": "001201",
        "version": VERSION,
        "selection_frozen": "2026-08-02",
        "selection_rule": (
            "Within task, exclude the frozen 18-session asset IDs, sort by "
            "date then asset ID, and select half-up ranks nearest j/11 for "
            "j=1,...,10. No outcome arrays were inspected."
        ),
        "asset_count": len(records),
        "excluded_frozen_v05_count": len(excluded_ids),
        "eligible_counts": population_counts,
        "selected_ranks_zero_based": selected_ranks,
        "selected": sorted(selected, key=lambda row: (row["task"], row["date"])),
    }
    output = args.output / "link_confirmation_manifest.json"
    write_json(output, payload)
    print(output)


if __name__ == "__main__":
    main()
