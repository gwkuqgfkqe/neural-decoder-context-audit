import unittest

import numpy as np

from neural_evidence.nested_estimators import (
    evaluate_fully_nested_audit,
    evaluate_nonlinear_neural_audit,
)
from neural_evidence.synthetic import generate_synthetic_dataset


class NestedEstimatorTests(unittest.TestCase):
    def test_fully_nested_scopes_exclude_predicted_and_outer_test_trials(self):
        dataset = generate_synthetic_dataset(n_trials=160, n_time=12)
        result = evaluate_fully_nested_audit(
            dataset,
            alpha_grid=(1.0, 10.0),
            n_bootstrap=10,
            n_permutations=3,
        )
        outer_test = set(result.test_indices)
        all_validation = set()
        for scope in result.fold_scopes:
            nuisance_train = set(scope.nuisance_train_trials)
            nuisance_validation = set(scope.nuisance_validation_trials)
            selection = set(scope.selection_train_trials) | set(
                scope.selection_validation_trials
            )
            self.assertFalse(nuisance_train & nuisance_validation)
            self.assertTrue(selection <= nuisance_train)
            self.assertFalse(selection & nuisance_validation)
            self.assertFalse(outer_test & nuisance_train)
            self.assertFalse(outer_test & nuisance_validation)
            self.assertFalse(all_validation & nuisance_validation)
            all_validation |= nuisance_validation
        self.assertEqual(all_validation, set(result.train_indices))

    def test_fully_nested_null_and_self_replacement_identity(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=15,
            neural_innovation_strength=0.0,
            innovation_scale=0.20,
            neural_noise=0.20,
        )
        result = evaluate_fully_nested_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_bootstrap=10,
        )
        self.assertLess(abs(result.exact_gain), 0.04)
        self.assertEqual(result.self_replacement_max_abs_error, 0.0)
        self.assertTrue(
            np.all(np.asarray(result.replacement_sources) != np.asarray(result.test_indices))
        )

    def test_fully_nested_signal_exceeds_replacement(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=15,
            neural_innovation_strength=1.8,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_fully_nested_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_bootstrap=10,
            n_permutations=5,
        )
        self.assertGreater(result.exact_gain, 0.05)
        self.assertLess(result.replacement_gain, result.exact_gain)
        self.assertLess(result.permutation_gain_mean, result.exact_gain)

    def test_nonlinear_neural_sensitivity_recovers_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=12,
            neural_innovation_strength=1.8,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_nonlinear_neural_audit(
            dataset,
            alpha_grid=(1.0, 10.0),
            n_components=64,
        )
        self.assertGreater(result.nonlinear_gain, 0.03)
        self.assertLess(result.nonlinear_replacement_gain, result.nonlinear_gain)

    def test_overlapping_outer_split_is_rejected(self):
        dataset = generate_synthetic_dataset(n_trials=160, n_time=12)
        with self.assertRaises(ValueError):
            evaluate_fully_nested_audit(
                dataset,
                train_indices=np.array([0, 1, 2]),
                test_indices=np.array([2, 3]),
                n_bootstrap=10,
            )


if __name__ == "__main__":
    unittest.main()
