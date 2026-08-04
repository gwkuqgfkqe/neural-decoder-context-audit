"""Run the frozen confirmation analysis untouched LINK confirmation analysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

from neural_evidence.link import load_link
from neural_evidence.nested_estimators import evaluate_fully_nested_audit
from neural_evidence.serialization import dumps_strict, write_json


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_SEED = 20260726
CONTEXTS = ("geometry_tensor", "causal_history")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "outputs"
            / "primary_analysis"
            / "link_confirmation_manifest.json"
        ),
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data" / "raw" / "link_confirmation"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "confirmation_analysis",
    )
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata(path: Path) -> tuple[str, str]:
    with NWBHDF5IO(str(path), "r") as io:
        identifier = str(io.read().identifier)
    date, task, _ = identifier.rsplit("_", 2)
    return date, task


def _serializable_metrics(result: object) -> dict[str, object]:
    payload = result.to_dict()
    return {
        key: value
        for key, value in payload.items()
        if key
        not in {
            "fold_scopes",
            "train_indices",
            "test_indices",
            "replacement_sources",
            "permutation_gains",
        }
    }


def _verify_inputs(
    manifest: dict[str, object], data_root: Path
) -> list[tuple[dict[str, object], Path]]:
    records = list(manifest["selected"])
    if len(records) != 20:
        raise ValueError(f"Expected 20 frozen confirmation records, found {len(records)}")
    task_counts = {
        task: sum(record["task"] == task for record in records)
        for task in ("CO", "RD")
    }
    if task_counts != {"CO": 10, "RD": 10}:
        raise ValueError(f"Unexpected confirmation task counts: {task_counts}")

    frozen_manifest = json.loads(
        (ROOT / "data" / "data_manifest.json").read_text(encoding="utf-8")
    )
    development_ids = {record["asset_id"] for record in frozen_manifest["link"]}
    selected_ids = {record["asset_id"] for record in records}
    if development_ids & selected_ids:
        raise AssertionError("Confirmation assets overlap the 18 development sessions")

    verified: list[tuple[dict[str, object], Path]] = []
    for record in records:
        path = data_root / Path(str(record["output"])).name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(record["size_bytes"]):
            raise ValueError(f"Size mismatch: {path}")
        observed = _sha256(path)
        if observed != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        date, task = _metadata(path)
        if date != record["date"] or task != record["task"]:
            raise ValueError(
                f"NWB metadata mismatch for {path}: {(date, task)} != "
                f"{(record['date'], record['task'])}"
            )
        verified.append((record, path))
    return verified


def _run_session(
    record: dict[str, object], path: Path, bootstrap: int
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for context in CONTEXTS:
        split = load_link(
            path,
            neural_signal="SpikingBandPower",
            neural_history_ms=160,
            neural_lead_ms=0,
            context_mode=context,
            output_history_ms=100,
            output_lead_ms=0,
            seed=PRIMARY_SEED,
        )
        result = evaluate_fully_nested_audit(
            split.dataset,
            seed=PRIMARY_SEED,
            train_indices=split.train_indices,
            test_indices=split.test_indices,
            n_bootstrap=bootstrap,
            n_permutations=0,
        )
        rows.append(
            {
                "asset_id": record["asset_id"],
                "date": record["date"],
                "task": record["task"],
                "file": path.name,
                "signal": "SpikingBandPower",
                "context_mode": context,
                "outer_seed": PRIMARY_SEED,
                **_serializable_metrics(result),
                "split_manifest": {
                    "train_indices": list(result.train_indices),
                    "test_indices": list(result.test_indices),
                    "replacement_sources": list(result.replacement_sources),
                    "fold_scopes": [scope.to_dict() for scope in result.fold_scopes],
                },
            }
        )
    return rows


def _summarize_confirmation(rows: list[dict[str, object]]) -> dict[str, object]:
    groups: dict[str, object] = {}
    for context in CONTEXTS:
        selected = [row for row in rows if row["context_mode"] == context]
        values = np.asarray([float(row["exact_gain"]) for row in selected])
        replacement = np.asarray(
            [float(row["replacement_gain"]) for row in selected]
        )
        groups[context] = {
            "n_sessions": len(selected),
            "mean_gain": float(values.mean()),
            "median_gain": float(np.median(values)),
            "positive_sessions": int(np.sum(values > 0)),
            "mean_replacement_gain": float(replacement.mean()),
            "exact_exceeds_replacement_sessions": int(
                np.sum(values > replacement)
            ),
            "task_means": {
                task: float(
                    np.mean(
                        [
                            float(row["exact_gain"])
                            for row in selected
                            if row["task"] == task
                        ]
                    )
                )
                for task in ("CO", "RD")
            },
            "task_replacement_means": {
                task: float(
                    np.mean(
                        [
                            float(row["replacement_gain"])
                            for row in selected
                            if row["task"] == task
                        ]
                    )
                )
                for task in ("CO", "RD")
            },
        }
    geometry = groups["geometry_tensor"]
    history = groups["causal_history"]
    gates = {
        "geometry_at_least_16_of_20_positive": (
            geometry["positive_sessions"] >= 16
        ),
        "geometry_task_means_positive": all(
            geometry["task_means"][task] > 0 for task in ("CO", "RD")
        ),
        "history_contracts_combined_mean": (
            history["mean_gain"] < geometry["mean_gain"]
        ),
        "geometry_exact_exceeds_replacement_at_least_16_of_20": (
            geometry["exact_exceeds_replacement_sessions"] >= 16
        ),
        "geometry_exact_exceeds_replacement_task_means": all(
            geometry["task_means"][task]
            > geometry["task_replacement_means"][task]
            for task in ("CO", "RD")
        ),
    }
    return {"groups": groups, "gates": gates, "all_gates_pass": all(gates.values())}


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    flattened = [
        {key: value for key, value in row.items() if key != "split_manifest"}
        for row in rows
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(flattened[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(flattened)


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    verified = _verify_inputs(manifest, args.data)
    args.output.mkdir(parents=True, exist_ok=True)

    session_rows: list[list[dict[str, object]]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_run_session, record, path, args.bootstrap): record
            for record, path in verified
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            rows = future.result()
            session_rows.append(rows)
            print(
                f"confirmation {completed}/{len(futures)} "
                f"{rows[0]['date']} {rows[0]['task']}",
                flush=True,
            )
    rows = [row for group in session_rows for row in group]
    rows.sort(key=lambda row: (row["date"], row["task"], row["context_mode"]))
    summary = _summarize_confirmation(rows)
    payload = {
        "protocol": "ANALYSIS_PROVENANCE.md",
        "source_manifest": str(args.manifest.resolve().relative_to(ROOT.resolve())),
        "source_manifest_sha256": _sha256(args.manifest),
        "rows": rows,
        **summary,
    }
    write_json(args.output / "link_confirmation_audit.json", payload)
    _write_csv(args.output / "link_confirmation_metrics.csv", rows)
    write_json(args.output / "link_confirmation_summary.json", summary)
    print(dumps_strict(summary), end="")
    if not summary["all_gates_pass"]:
        raise SystemExit("One or more frozen confirmation analysis confirmation gates failed")


if __name__ == "__main__":
    main()
