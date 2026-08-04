import unittest

from neural_evidence.estimators import (
    evaluate_decoders,
    evaluate_decoders_nested,
)
from neural_evidence.synthetic import generate_synthetic_dataset


class ConditionalNeuralEvidenceTests(unittest.TestCase):
    def test_template_signal_is_not_mistaken_for_trial_specific_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=240,
            n_time=40,
            neural_innovation_strength=0.0,
            innovation_scale=0.20,
            neural_noise=0.20,
        )
        result = evaluate_decoders(dataset)
        self.assertGreater(result.neural_r2, 0.50)
        self.assertLess(abs(result.delta_neural_r2), 0.04)

    def test_trial_specific_signal_produces_incremental_gain(self):
        dataset = generate_synthetic_dataset(
            n_trials=240,
            n_time=40,
            neural_innovation_strength=2.0,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_decoders(dataset)
        self.assertGreater(result.delta_neural_r2, 0.05)
        self.assertLess(
            result.delta_neural_r2_context_matched,
            result.delta_neural_r2,
        )

    def test_invalid_trial_count_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_synthetic_dataset(n_trials=241, n_conditions=8)

    def test_overlapping_explicit_splits_are_rejected(self):
        dataset = generate_synthetic_dataset(
            n_trials=240,
            n_time=20,
            neural_noise=0.20,
        )
        with self.assertRaises(ValueError):
            evaluate_decoders(
                dataset,
                train_indices=[0, 1, 2],
                test_indices=[2, 3],
                n_bootstrap=10,
            )

    def test_nested_selection_reports_model_specific_penalties(self):
        dataset = generate_synthetic_dataset(
            n_trials=240,
            n_time=20,
            neural_noise=0.20,
        )
        result = evaluate_decoders_nested(
            dataset,
            alpha_grid=(1.0, 10.0),
            n_bootstrap=10,
        )
        self.assertIn(result.context_alpha, (1.0, 10.0))
        self.assertIn(result.full_alpha, (1.0, 10.0))
        self.assertEqual(result.crossfit_folds, 5)

    def test_nested_innovation_estimator_respects_the_synthetic_null(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=0.0,
            innovation_scale=0.20,
            neural_noise=0.20,
        )
        result = evaluate_decoders_nested(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_bootstrap=10,
        )
        self.assertGreater(result.neural_r2, 0.50)
        self.assertLess(abs(result.delta_innovation_r2), 0.04)

    def test_nested_innovation_estimator_recovers_exact_trial_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=2.0,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_decoders_nested(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            n_bootstrap=10,
        )
        self.assertGreater(result.delta_innovation_r2, 0.05)
        self.assertLess(
            result.delta_innovation_r2_context_matched,
            result.delta_innovation_r2,
        )

    def test_nested_estimator_rejects_overlapping_explicit_splits(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_noise=0.20,
        )
        with self.assertRaises(ValueError):
            evaluate_decoders_nested(
                dataset,
                train_indices=[0, 1, 2],
                test_indices=[2, 3],
                n_bootstrap=10,
            )


if __name__ == "__main__":
    unittest.main()
