import unittest

from neural_evidence.specification_estimators import (
    evaluate_block_ridge_audit,
    evaluate_replacement_audit,
    evaluate_rff_context_audit,
)
from neural_evidence.synthetic import (
    generate_continuous_context_null,
    generate_synthetic_dataset,
)


class SpecificationEstimatorTests(unittest.TestCase):
    def test_block_ridge_respects_the_template_null(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=0.0,
            innovation_scale=0.20,
            neural_noise=0.20,
        )
        result = evaluate_block_ridge_audit(
            dataset,
            penalty_grid=(1.0, 10.0, 100.0),
            n_bootstrap=20,
        )
        self.assertLess(abs(result.delta_block_r2), 0.04)

    def test_block_ridge_recovers_trial_specific_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=2.0,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_block_ridge_audit(
            dataset,
            penalty_grid=(1.0, 10.0, 100.0),
            n_bootstrap=20,
        )
        self.assertGreater(result.delta_block_r2, 0.05)

    def test_source_context_replacement_destroys_injected_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=2.0,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_replacement_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
        )
        self.assertGreater(result.exact_gain, 0.05)
        self.assertLess(result.source_context_gain, result.exact_gain)

    def test_continuous_context_null_has_no_source_replacement_gap(self):
        dataset = generate_continuous_context_null(
            n_trials=200,
            n_time=20,
        )
        result = evaluate_replacement_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
        )
        self.assertLess(abs(result.exact_gain), 0.03)
        self.assertLess(
            abs(result.exact_gain - result.source_context_gain),
            0.03,
        )
        self.assertLess(
            result.nearest_distance_mean,
            result.random_distance_mean,
        )

    def test_rff_context_audit_respects_the_template_null(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=0.0,
            innovation_scale=0.20,
            neural_noise=0.20,
        )
        result = evaluate_rff_context_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            gamma_multipliers=(1.0,),
            n_components=64,
            n_bootstrap=20,
        )
        self.assertLess(abs(result.delta_innovation_r2), 0.04)

    def test_rff_context_audit_recovers_trial_specific_signal(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_innovation_strength=2.0,
            innovation_scale=0.35,
            neural_noise=0.20,
        )
        result = evaluate_rff_context_audit(
            dataset,
            alpha_grid=(1.0, 10.0, 100.0),
            gamma_multipliers=(1.0,),
            n_components=64,
            n_bootstrap=20,
        )
        self.assertGreater(result.delta_innovation_r2, 0.05)

    def test_estimators_reject_overlapping_splits(self):
        dataset = generate_synthetic_dataset(
            n_trials=160,
            n_time=20,
            neural_noise=0.20,
        )
        for evaluator in (
            evaluate_block_ridge_audit,
            evaluate_replacement_audit,
        ):
            with self.assertRaises(ValueError):
                evaluator(
                    dataset,
                    train_indices=[0, 1, 2],
                    test_indices=[2, 3],
                )


if __name__ == "__main__":
    unittest.main()
