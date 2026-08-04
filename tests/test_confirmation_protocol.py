"""Unit tests for frozen confirmation analysis summary gates."""

from __future__ import annotations

import unittest

from scripts.run_link_confirmation import _summarize_confirmation
from scripts.run_nonlinear_seed_sensitivity import RFF_SEEDS, _summarize_nonlinear


class ConfirmationProtocolTests(unittest.TestCase):
    def test_confirmation_summary_applies_all_frozen_gates(self) -> None:
        rows = []
        for index in range(20):
            task = "CO" if index < 10 else "RD"
            rows.append(
                {
                    "task": task,
                    "context_mode": "geometry_tensor",
                    "exact_gain": 0.04 if index < 18 else -0.01,
                    "replacement_gain": -0.02 if index < 18 else 0.0,
                }
            )
            rows.append(
                {
                    "task": task,
                    "context_mode": "causal_history",
                    "exact_gain": 0.005,
                    "replacement_gain": -0.01,
                }
            )
        summary = _summarize_confirmation(rows)
        self.assertTrue(summary["all_gates_pass"])
        self.assertEqual(
            summary["groups"]["geometry_tensor"]["positive_sessions"], 18
        )

    def test_nonlinear_summary_requires_every_prespecified_seed(self) -> None:
        link_rows = []
        nlb_rows = []
        for seed in RFF_SEEDS:
            for task in ("CO", "RD"):
                link_rows.extend(
                    [
                        {
                            "rff_seed": seed,
                            "context_mode": "geometry_tensor",
                            "task": task,
                            "nonlinear_gain": 0.02,
                        },
                        {
                            "rff_seed": seed,
                            "context_mode": "causal_history",
                            "task": task,
                            "nonlinear_gain": 0.005,
                        },
                    ]
                )
            nlb_rows.extend(
                [
                    {
                        "rff_seed": seed,
                        "dataset": "MC_Maze",
                        "nonlinear_gain": 0.0,
                    },
                    {
                        "rff_seed": seed,
                        "dataset": "MC_RTT",
                        "nonlinear_gain": 0.04,
                    },
                ]
            )
        summary = _summarize_nonlinear(link_rows, nlb_rows)
        self.assertTrue(summary["all_gates_pass"])
        self.assertEqual(
            set(summary["seeds"]), {str(seed) for seed in RFF_SEEDS}
        )


if __name__ == "__main__":
    unittest.main()
