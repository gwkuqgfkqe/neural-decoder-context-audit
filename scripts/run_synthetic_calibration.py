"""Run the frozen matched-seed primary analysis synthetic calibration."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neural_evidence.nested_estimators import evaluate_fully_nested_audit
from neural_evidence.serialization import dumps_strict, write_json
from neural_evidence.synthetic import generate_synthetic_dataset


REGIMES = {
    "template_only": {
        "neural_innovation_strength": 0.0,
        "innovation_scale": 0.20,
    },
    "weak": {
        "neural_innovation_strength": 0.8,
        "innovation_scale": 0.25,
    },
    "strong": {
        "neural_innovation_strength": 1.8,
        "innovation_scale": 0.35,
    },
}
SEEDS = tuple(range(20260726, 20260736))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--permutations", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for regime, parameters in REGIMES.items():
            print(f"synthetic {seed} {regime}", flush=True)
            dataset = generate_synthetic_dataset(
                seed=seed,
                neural_noise=0.20,
                **parameters,
            )
            result = evaluate_fully_nested_audit(
                dataset,
                seed=seed,
                n_bootstrap=args.bootstrap,
                n_permutations=args.permutations,
            )
            rows.append(
                {
                    "seed": seed,
                    "regime": regime,
                    **parameters,
                    **result.to_dict(),
                }
            )
    serializable_rows = []
    for row in rows:
        serializable_rows.append(
            {
                key: value
                for key, value in row.items()
                if key not in {
                    "fold_scopes",
                    "train_indices",
                    "test_indices",
                    "replacement_sources",
                    "permutation_gains",
                }
            }
        )
    with (args.output / "synthetic_matched_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=serializable_rows[0].keys(),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(serializable_rows)

    summary: dict[str, object] = {}
    for regime in REGIMES:
        selected = [row for row in rows if row["regime"] == regime]
        exact = np.asarray([row["exact_gain"] for row in selected], dtype=float)
        replacement = np.asarray(
            [row["replacement_gain"] for row in selected], dtype=float
        )
        permutation = np.asarray(
            [row["permutation_gain_mean"] for row in selected], dtype=float
        )
        summary[regime] = {
            "n_seeds": len(selected),
            "exact_mean": float(exact.mean()),
            "exact_median": float(np.median(exact)),
            "exact_min": float(exact.min()),
            "exact_max": float(exact.max()),
            "replacement_mean": float(replacement.mean()),
            "permutation_mean": float(permutation.mean()),
            "exact_above_replacement_seeds": int(np.sum(exact > replacement)),
            "exact_above_permutation_mean_seeds": int(
                np.sum(exact > permutation)
            ),
        }
    gates = {
        "template_median_abs_below_0_03": (
            abs(summary["template_only"]["exact_median"]) < 0.03
        ),
        "strong_median_above_0_05": summary["strong"]["exact_median"] > 0.05,
        "strong_exact_exceeds_replacement_9_of_10": (
            summary["strong"]["exact_above_replacement_seeds"] >= 9
        ),
        "median_monotonic": (
            summary["template_only"]["exact_median"]
            < summary["weak"]["exact_median"]
            < summary["strong"]["exact_median"]
        ),
    }
    payload = {
        "protocol": "ANALYSIS_PROVENANCE.md",
        "seeds": list(SEEDS),
        "regimes": REGIMES,
        "summary": summary,
        "gates": gates,
        "all_gates_pass": all(gates.values()),
        "rows": rows,
    }
    write_json(args.output / "synthetic_matched_seed_audit.json", payload)
    print(dumps_strict({"summary": summary, "gates": gates}), end="")
    if not payload["all_gates_pass"]:
        raise SystemExit("One or more frozen synthetic gates failed")


if __name__ == "__main__":
    main()
