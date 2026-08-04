"""Run the frozen confirmation analysis nonlinear-neural random-feature seed sensitivity."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

from neural_evidence.link import load_link
from neural_evidence.mc_maze import load_mc_maze
from neural_evidence.mc_rtt import load_mc_rtt
from neural_evidence.nested_estimators import evaluate_nonlinear_neural_audit
from neural_evidence.serialization import dumps_strict, write_json


ROOT = Path(__file__).resolve().parents[1]
OUTER_SEED = 20260726
RFF_SEEDS = (20260802, 20260803, 20260804)
CONTEXTS = ("geometry_tensor", "causal_history")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--link", type=Path, required=True)
    parser.add_argument("--maze", type=Path, required=True)
    parser.add_argument("--rtt", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "confirmation_analysis",
    )
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def _metadata(path: Path) -> tuple[str, str]:
    with NWBHDF5IO(str(path), "r") as io:
        identifier = str(io.read().identifier)
    date, task, _ = identifier.rsplit("_", 2)
    return date, task


def _run_link_session(path: Path) -> list[dict[str, object]]:
    date, task = _metadata(path)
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
            seed=OUTER_SEED,
        )
        for rff_seed in RFF_SEEDS:
            result = evaluate_nonlinear_neural_audit(
                split.dataset,
                seed=OUTER_SEED,
                rff_seed=rff_seed,
                train_indices=split.train_indices,
                test_indices=split.test_indices,
            )
            rows.append(
                {
                    "date": date,
                    "task": task,
                    "file": path.name,
                    "signal": "SpikingBandPower",
                    "context_mode": context,
                    **result.to_dict(),
                }
            )
    return rows


def _run_nlb(maze: Path, rtt: Path) -> list[dict[str, object]]:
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
    for dataset_name, context, split in configurations:
        for rff_seed in RFF_SEEDS:
            result = evaluate_nonlinear_neural_audit(
                split.dataset,
                seed=OUTER_SEED,
                rff_seed=rff_seed,
                train_indices=split.train_indices,
                test_indices=split.test_indices,
            )
            rows.append(
                {
                    "dataset": dataset_name,
                    "context_mode": context,
                    **result.to_dict(),
                }
            )
    return rows


def _summarize_nonlinear(
    link_rows: list[dict[str, object]], nlb_rows: list[dict[str, object]]
) -> dict[str, object]:
    seed_summaries: dict[str, object] = {}
    gates: dict[str, bool] = {}
    for seed in RFF_SEEDS:
        geometry = [
            row
            for row in link_rows
            if row["rff_seed"] == seed and row["context_mode"] == "geometry_tensor"
        ]
        history = [
            row
            for row in link_rows
            if row["rff_seed"] == seed and row["context_mode"] == "causal_history"
        ]
        nlb = {row["dataset"]: row for row in nlb_rows if row["rff_seed"] == seed}
        geometry_task_means = {
            task: float(
                np.mean(
                    [float(row["nonlinear_gain"]) for row in geometry if row["task"] == task]
                )
            )
            for task in ("CO", "RD")
        }
        seed_summaries[str(seed)] = {
            "link_geometry_mean": float(
                np.mean([float(row["nonlinear_gain"]) for row in geometry])
            ),
            "link_geometry_task_means": geometry_task_means,
            "link_history_mean": float(
                np.mean([float(row["nonlinear_gain"]) for row in history])
            ),
            "mc_maze_gain": float(nlb["MC_Maze"]["nonlinear_gain"]),
            "mc_rtt_gain": float(nlb["MC_RTT"]["nonlinear_gain"]),
        }
        gates[f"seed{seed}_link_geometry_task_means_positive"] = all(
            geometry_task_means[task] > 0 for task in ("CO", "RD")
        )
        gates[f"seed{seed}_maze_abs_gain_below_0_02"] = (
            abs(float(nlb["MC_Maze"]["nonlinear_gain"])) < 0.02
        )
        gates[f"seed{seed}_rtt_gain_positive"] = (
            float(nlb["MC_RTT"]["nonlinear_gain"]) > 0
        )
    return {
        "seeds": seed_summaries,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    paths = sorted(
        path for path in args.link.glob("*.nwb") if not path.name.startswith("._")
    )
    if len(paths) != 18:
        raise ValueError(f"Expected 18 paired LINK files, found {len(paths)}")
    args.output.mkdir(parents=True, exist_ok=True)

    session_rows: list[list[dict[str, object]]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(_run_link_session, path): path for path in paths}
        for completed, future in enumerate(as_completed(futures), start=1):
            rows = future.result()
            session_rows.append(rows)
            print(
                f"nonlinear seeds {completed}/{len(futures)} "
                f"{rows[0]['date']} {rows[0]['task']}",
                flush=True,
            )
    link_rows = [row for group in session_rows for row in group]
    link_rows.sort(
        key=lambda row: (row["date"], row["task"], row["context_mode"], row["rff_seed"])
    )
    nlb_rows = _run_nlb(args.maze, args.rtt)
    nlb_rows.sort(key=lambda row: (row["dataset"], row["rff_seed"]))
    summary = _summarize_nonlinear(link_rows, nlb_rows)

    _write_csv(args.output / "link_nonlinear_neural_seed_metrics.csv", link_rows)
    _write_csv(args.output / "nlb_nonlinear_neural_seed_metrics.csv", nlb_rows)
    write_json(
        args.output / "nonlinear_neural_seed_audit.json",
        {
            "protocol": "ANALYSIS_PROVENANCE.md",
            "link_rows": link_rows,
            "nlb_rows": nlb_rows,
            **summary,
        },
    )
    write_json(args.output / "nonlinear_neural_seed_summary.json", summary)
    print(dumps_strict(summary), end="")
    if not summary["all_gates_pass"]:
        raise SystemExit("One or more frozen confirmation analysis nonlinear-neural gates failed")


if __name__ == "__main__":
    main()
