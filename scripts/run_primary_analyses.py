"""Run frozen primary analysis fully nested audits on existing LINK and NLB data."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from pynwb import NWBHDF5IO

from neural_evidence.link import load_link
from neural_evidence.mc_maze import load_mc_maze
from neural_evidence.mc_rtt import load_mc_rtt
from neural_evidence.nested_estimators import (
    evaluate_fully_nested_audit,
    evaluate_nonlinear_neural_audit,
)
from neural_evidence.serialization import dumps_strict, write_json


SEEDS = (20260726, 20260727, 20260728)
SIGNALS = ("SpikingBandPower", "ThresholdCrossings")
CONTEXTS = ("geometry_tensor", "causal_history")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--link", type=Path, required=True)
    parser.add_argument("--maze", type=Path, required=True)
    parser.add_argument("--rtt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--section", choices=("all", "link", "nlb"), default="all"
    )
    return parser.parse_args()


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


def _run_link_session(path_string: str, bootstrap: int) -> dict[str, object]:
    path = Path(path_string)
    date, task = _metadata(path)
    rows: list[dict[str, object]] = []
    prediction_records: list[dict[str, object]] = []
    nonlinear_rows: list[dict[str, object]] = []
    for signal in SIGNALS:
        for context in CONTEXTS:
            for seed in SEEDS:
                split = load_link(
                    path,
                    neural_signal=signal,
                    neural_history_ms=160,
                    neural_lead_ms=0,
                    context_mode=context,
                    output_history_ms=100,
                    output_lead_ms=0,
                    seed=seed,
                )
                with_predictions = (
                    signal == "SpikingBandPower"
                    and context == "geometry_tensor"
                    and seed == SEEDS[0]
                )
                evaluated = evaluate_fully_nested_audit(
                    split.dataset,
                    seed=seed,
                    train_indices=split.train_indices,
                    test_indices=split.test_indices,
                    n_bootstrap=bootstrap,
                    n_permutations=100 if with_predictions else 0,
                    return_predictions=with_predictions,
                )
                if with_predictions:
                    result, predictions = evaluated
                    prediction_records.append(
                        {
                            "signal": signal,
                            "context": context,
                            "seed": seed,
                            "behavior": predictions.behavior,
                            "context_prediction": predictions.context,
                            "exact_prediction": predictions.exact,
                            "replacement_prediction": predictions.replacement,
                            "train_indices": predictions.train_indices,
                            "test_indices": predictions.test_indices,
                            "replacement_sources": predictions.replacement_sources,
                            "per_trial_context_mse": predictions.per_trial_context_mse,
                            "per_trial_exact_mse": predictions.per_trial_exact_mse,
                            "per_trial_replacement_mse": predictions.per_trial_replacement_mse,
                        }
                    )
                else:
                    result = evaluated
                rows.append(
                    {
                        "date": date,
                        "task": task,
                        "file": path.name,
                        "signal": signal,
                        "context_mode": context,
                        "outer_seed": seed,
                        **_serializable_metrics(result),
                        "split_manifest": {
                            "train_indices": list(result.train_indices),
                            "test_indices": list(result.test_indices),
                            "replacement_sources": list(result.replacement_sources),
                            "fold_scopes": [
                                scope.to_dict() for scope in result.fold_scopes
                            ],
                        },
                    }
                )
            if signal == "SpikingBandPower":
                split = load_link(
                    path,
                    neural_signal=signal,
                    neural_history_ms=160,
                    neural_lead_ms=0,
                    context_mode=context,
                    output_history_ms=100,
                    output_lead_ms=0,
                    seed=SEEDS[0],
                )
                nonlinear = evaluate_nonlinear_neural_audit(
                    split.dataset,
                    train_indices=split.train_indices,
                    test_indices=split.test_indices,
                )
                nonlinear_rows.append(
                    {
                        "date": date,
                        "task": task,
                        "file": path.name,
                        "signal": signal,
                        "context_mode": context,
                        **nonlinear.to_dict(),
                    }
                )
    return {
        "date": date,
        "task": task,
        "rows": rows,
        "nonlinear_rows": nonlinear_rows,
        "prediction_records": prediction_records,
    }


def _flatten_csv(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {key: value for key, value in row.items() if key != "split_manifest"}
        for row in rows
    ]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _summarize_link(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for seed in SEEDS:
        for signal in SIGNALS:
            for context in CONTEXTS:
                selected = [
                    row
                    for row in rows
                    if row["outer_seed"] == seed
                    and row["signal"] == signal
                    and row["context_mode"] == context
                ]
                key = f"seed{seed}_{signal}_{context}"
                values = np.asarray([row["exact_gain"] for row in selected])
                summary[key] = {
                    "n_sessions": len(selected),
                    "mean_gain": float(values.mean()),
                    "median_gain": float(np.median(values)),
                    "positive_sessions": int(np.sum(values > 0)),
                    "mean_replacement_gain": float(
                        np.mean([row["replacement_gain"] for row in selected])
                    ),
                    "mean_mse_reduction_percent": float(
                        np.mean([row["mse_reduction_percent"] for row in selected])
                    ),
                    "task_means": {
                        task: float(
                            np.mean(
                                [
                                    row["exact_gain"]
                                    for row in selected
                                    if row["task"] == task
                                ]
                            )
                        )
                        for task in ("CO", "RD")
                    },
                }
    primary_geometry = {
        signal: summary[f"seed{SEEDS[0]}_{signal}_geometry_tensor"]
        for signal in SIGNALS
    }
    primary_history = {
        signal: summary[f"seed{SEEDS[0]}_{signal}_causal_history"]
        for signal in SIGNALS
    }
    gates = {
        "geometry_positive_both_signals": all(
            primary_geometry[signal]["mean_gain"] > 0 for signal in SIGNALS
        ),
        "geometry_at_least_14_of_18_both_signals": all(
            primary_geometry[signal]["positive_sessions"] >= 14
            for signal in SIGNALS
        ),
        "history_contracts_both_signals": all(
            primary_history[signal]["mean_gain"]
            < primary_geometry[signal]["mean_gain"]
            for signal in SIGNALS
        ),
    }
    return {"groups": summary, "gates": gates, "all_gates_pass": all(gates.values())}


def _run_nlb(maze: Path, rtt: Path, bootstrap: int) -> dict[str, object]:
    configurations = [
        ("MC_Maze", "template", load_mc_maze(maze, neural_lead_ms=80)),
        (
            "MC_RTT",
            "lag_matched_output_history",
            load_mc_rtt(
                rtt,
                context_mode="causal_history",
                neural_lead_ms=80,
                output_lead_ms=80,
            ),
        ),
    ]
    rows: list[dict[str, object]] = []
    nonlinear_rows: list[dict[str, object]] = []
    for dataset_name, context, split in configurations:
        for seed in SEEDS:
            result = evaluate_fully_nested_audit(
                split.dataset,
                seed=seed,
                train_indices=split.train_indices,
                test_indices=split.test_indices,
                n_bootstrap=bootstrap,
                n_permutations=100 if seed == SEEDS[0] else 0,
            )
            rows.append(
                {
                    "dataset": dataset_name,
                    "context_mode": context,
                    "estimator_seed": seed,
                    **_serializable_metrics(result),
                    "split_manifest": {
                        "train_indices": list(result.train_indices),
                        "test_indices": list(result.test_indices),
                        "replacement_sources": list(result.replacement_sources),
                        "fold_scopes": [scope.to_dict() for scope in result.fold_scopes],
                    },
                }
            )
        nonlinear = evaluate_nonlinear_neural_audit(
            split.dataset,
            train_indices=split.train_indices,
            test_indices=split.test_indices,
        )
        nonlinear_rows.append(
            {
                "dataset": dataset_name,
                "context_mode": context,
                **nonlinear.to_dict(),
            }
        )
    primary = {row["dataset"]: row for row in rows if row["estimator_seed"] == SEEDS[0]}
    gates = {
        "maze_abs_gain_below_0_01": abs(primary["MC_Maze"]["exact_gain"]) < 0.01,
        "rtt_gain_positive": primary["MC_RTT"]["exact_gain"] > 0,
        "nonlinear_maze_abs_below_0_02": abs(
            next(row for row in nonlinear_rows if row["dataset"] == "MC_Maze")[
                "nonlinear_gain"
            ]
        )
        < 0.02,
        "nonlinear_rtt_positive": next(
            row for row in nonlinear_rows if row["dataset"] == "MC_RTT"
        )["nonlinear_gain"]
        > 0,
    }
    return {
        "rows": rows,
        "nonlinear_rows": nonlinear_rows,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    all_gates = []
    if args.section in {"all", "link"}:
        paths = sorted(
            path for path in args.link.glob("*.nwb") if not path.name.startswith("._")
        )
        if len(paths) != 18:
            raise ValueError(f"Expected 18 paired LINK files, found {len(paths)}")
        session_results: list[dict[str, object]] = []
        # A thread pool avoids platform semaphore limits in restricted
        # reproduction environments. NumPy/BLAS releases the GIL for the
        # expensive linear algebra; each worker opens a different NWB file.
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_run_link_session, str(path), args.bootstrap): path
                for path in paths
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                session_results.append(result)
                print(
                    f"LINK {completed}/{len(paths)} {result['date']} {result['task']}",
                    flush=True,
                )
        session_results.sort(key=lambda row: (row["date"], row["task"]))
        rows = [row for result in session_results for row in result["rows"]]
        nonlinear_rows = [
            row for result in session_results for row in result["nonlinear_rows"]
        ]
        link_summary = _summarize_link(rows)
        write_json(
            args.output / "link_fully_nested_audit.json",
            {"rows": rows, "nonlinear_rows": nonlinear_rows, **link_summary},
        )
        _write_csv(args.output / "link_fully_nested_metrics.csv", _flatten_csv(rows))
        _write_csv(args.output / "link_nonlinear_neural_metrics.csv", nonlinear_rows)
        prediction_directory = args.output / "link_prediction_source_data"
        prediction_directory.mkdir(exist_ok=True)
        for result in session_results:
            for record in result["prediction_records"]:
                np.savez_compressed(
                    prediction_directory
                    / f"{result['date']}_{result['task']}_sbp_geometry.npz",
                    **{key: value for key, value in record.items() if isinstance(value, np.ndarray)},
                )
        print(dumps_strict(link_summary), end="")
        all_gates.append(link_summary["all_gates_pass"])

    if args.section in {"all", "nlb"}:
        nlb = _run_nlb(args.maze, args.rtt, args.bootstrap)
        write_json(args.output / "nlb_fully_nested_audit.json", nlb)
        _write_csv(
            args.output / "nlb_fully_nested_metrics.csv",
            _flatten_csv(nlb["rows"]),
        )
        _write_csv(
            args.output / "nlb_nonlinear_neural_metrics.csv",
            nlb["nonlinear_rows"],
        )
        print(dumps_strict({"nlb_gates": nlb["gates"]}), end="")
        all_gates.append(nlb["all_gates_pass"])

    if not all(all_gates):
        raise SystemExit("One or more frozen primary analysis existing-data gates failed")


if __name__ == "__main__":
    main()
