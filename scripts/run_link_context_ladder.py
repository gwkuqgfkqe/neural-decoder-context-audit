"""Run the complete primary SBP context ladder with fully nested nuisances."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

from neural_evidence.link import load_link
from neural_evidence.nested_estimators import evaluate_fully_nested_audit
from neural_evidence.serialization import dumps_strict, write_json


CONTEXTS = (
    "phase_only",
    "condition_phase",
    "geometry_additive",
    "geometry_tensor",
    "causal_history",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--link", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def _metadata(path: Path) -> tuple[str, str]:
    with NWBHDF5IO(str(path), "r") as io:
        identifier = str(io.read().identifier)
    date, task, _ = identifier.rsplit("_", 2)
    return date, task


def _run(path_string: str, bootstrap: int) -> list[dict[str, object]]:
    path = Path(path_string)
    date, task = _metadata(path)
    rows = []
    for context in CONTEXTS:
        split = load_link(
            path,
            neural_signal="SpikingBandPower",
            neural_history_ms=160,
            neural_lead_ms=0,
            context_mode=context,
            output_history_ms=100,
            output_lead_ms=0,
            seed=20260726,
        )
        result = evaluate_fully_nested_audit(
            split.dataset,
            train_indices=split.train_indices,
            test_indices=split.test_indices,
            n_bootstrap=bootstrap,
        )
        payload = result.to_dict()
        rows.append(
            {
                "date": date,
                "task": task,
                "file": path.name,
                "context_mode": context,
                **{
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
                },
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(
        path for path in args.link.glob("*.nwb") if not path.name.startswith("._")
    )
    rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_run, str(path), args.bootstrap): path for path in paths}
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            print(f"ladder {completed}/{len(paths)}", flush=True)
    rows.sort(key=lambda row: (row["context_mode"], row["date"], row["task"]))
    with (args.output / "link_fully_nested_ladder_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for context in CONTEXTS:
        selected = [row for row in rows if row["context_mode"] == context]
        summary[context] = {
            "mean_gain": float(np.mean([row["exact_gain"] for row in selected])),
            "positive_sessions": int(np.sum([row["exact_gain"] > 0 for row in selected])),
            "task_means": {
                task: {
                    "context_r2": float(
                        np.mean(
                            [row["context_r2"] for row in selected if row["task"] == task]
                        )
                    ),
                    "gain": float(
                        np.mean(
                            [row["exact_gain"] for row in selected if row["task"] == task]
                        )
                    ),
                }
                for task in ("CO", "RD")
            },
        }
    payload = {"contexts": list(CONTEXTS), "summary": summary}
    write_json(args.output / "link_fully_nested_ladder_summary.json", payload)
    print(dumps_strict(payload), end="")


if __name__ == "__main__":
    main()
