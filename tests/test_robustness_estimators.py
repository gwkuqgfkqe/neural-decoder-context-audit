import unittest

import numpy as np

from neural_evidence.robustness_estimators import (
    _ranked_replacement_sources,
    evaluate_replacement_pool_audit,
)
from neural_evidence.synthetic import (
    generate_continuous_context_null,
    generate_synthetic_dataset,
)


class RobustnessEstimatorTests(unittest.TestCase):
    def test_ranked_sources_are_local_distinct_and_same_condition(self):
        dataset = generate_continuous_context_null(
            n_trials=320,
            n_time=20,
        )
        train = np.arange(160)
        test = np.arange(160, 240)
        sources, distances = _ranked_replacement_sources(
            dataset=dataset,
            train_indices=train,
            test_indices=test,
            n_ranks=5,
        )
        self.assertEqual(sources.shape, (5, len(test)))
        self.assertTrue(np.all(np.diff(distances, axis=0) >= -1e-12))
        for target_position, target_index in enumerate(test):
            selected = sources[:, target_position]
            self.assertNotIn(target_index, selected)
            self.assertEqual(len(set(selected)), 5)
            self.assertTrue(
                np.all(
                    dataset.condition[selected, 0]
                    == dataset.condition[target_index, 0]
                )
            )

    def test_pool_respects_continuous_context_null(self):
        dataset = generate_continuous_context_null(
            n_trials=320,
            n_time=20,
        )
        result = evaluate_replacement_pool_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_ranks=5,
        )
        self.assertLess(abs(result.exact_gain), 0.03)
        for gain in result.rank_gains:
            self.assertLess(abs(gain), 0.03)
            self.assertLess(abs(gain - result.exact_gain), 0.03)

    def test_pool_destroys_strong_trial_specific_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=240,
            n_time=20,
            seed=20260728,
            neural_innovation_strength=1.8,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_replacement_pool_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_ranks=5,
        )
        self.assertGreater(result.exact_gain, 0.05)
        self.assertEqual(result.ranks_below_exact, 5)

    def test_pool_rejects_overlapping_explicit_splits(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
        )
        with self.assertRaises(ValueError):
            evaluate_replacement_pool_audit(
                dataset,
                train_indices=[0, 1, 2],
                test_indices=[2, 3],
            )


if __name__ == "__main__":
    unittest.main()
