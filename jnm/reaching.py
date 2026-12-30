"""Refit early models, then apply their coefficients to the prescribed later blocks."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def fit_and_freeze(dataset, base, config, mode, later):
    from bounded_context import ContextModelFactory
    from fixed_prediction import capture_components
    from neural_evidence import nested_estimators as ne
    from neural_evidence.pipeline_nested_estimators import evaluate_pipeline_nested_audit

    train, test = base["train_indices"], base["test_indices"]
    factory = ne._default_context_model
    extra = {}
    if "bounded" in mode:
        factory = ContextModelFactory(dataset.context)
        extra["matching_context"] = factory.matching_context(train)
    folds = dict(alpha_grid=tuple(config["alpha_grid"]), crossfit_folds=config["crossfit_folds"],
                 inner_validation_size=config["inner_validation_size"], context_model_factory=factory)
    result = evaluate_pipeline_nested_audit(
        dataset, seed=config["seed"], train_indices=train, test_indices=test,
        n_bootstrap=config["bootstrap"], n_permutations=config["permutations"], **folds, **extra)
    if not later:
        return result.to_dict(), None

    # The original scorer returns metrics, not coefficients. Repeat its final
    # training step with the selected penalties, using only the early training blocks.
    by, bx, _ = ne._fully_nested_nuisance_predictions(
        dataset, trial_indices=train, seed=config["seed"] + 21, **folds)
    c, x, y = (ne._flatten_trials(values, train)
               for values in (dataset.context, dataset.neural, dataset.behavior))
    rx, ry = x - bx.reshape(x.shape), y - by.reshape(y.shape)
    frozen = capture_components(
        context_model=factory(result.final_context_alpha, train, "final_context").fit(c, y),
        residualizer=factory(result.final_residualizer_alpha, train, "final_residualizer").fit(c, x),
        innovation_model=ne._ridge(result.innovation_alpha).fit(rx, ry),
        training_residual_neural=rx, training_residual_behavior=ry)
    return result.to_dict(), frozen


def compare(scores, reference, label):
    for key in ("train_trials", "test_trials", "final_context_alpha", "final_residualizer_alpha",
                "innovation_alpha", "context_r2", "exact_r2", "context_mse", "exact_mse",
                "replacement_mse", "exact_gain", "replacement_gain", "exact_gain_ci_low", "exact_gain_ci_high"):
        np.testing.assert_allclose(scores[key], reference[key], rtol=1e-7, atol=1e-8,
                                   err_msg=f"{label}: {key}")


def refit(source, raw, output, recordings, modes):
    here = source / "analysis/reaching"
    sys.path[:0] = [str(here), str(here.parent / "finger_and_benchmarks")]
    from fixed_prediction import dataset_for, score_fixed
    from sabes_extension import load_native
    from neural_evidence.serialization import write_json

    config = json.loads((here / "settings.json").read_text())
    later = json.loads((here / "later_blocks.json").read_text())
    refs = {k: pd.read_csv(source / f"article/data/reaching_{k}.csv").set_index(["file", "context"])
            for k in ("early", "capped", "later")}
    if set(modes) - set(config["contexts"]):
        raise ValueError(f"Unknown model. Choose from {config['contexts']}")
    output.mkdir()
    for recording in recordings:
        path = raw / recording
        early, _ = load_native(path, config)
        schedule = later.get(path.name)
        if schedule:
            fixed = {k: np.array(schedule[k], dtype=int) for k in ("train", "test")}
            late, _ = load_native(path, dict(config, max_duration_seconds=config["tail_stop_seconds"]),
                                  fixed_block_split=fixed)
            np.testing.assert_array_equal(early["block_ids"][early["train_indices"]], fixed["train"])
            np.testing.assert_array_equal(late["block_ids"][late["test_indices"]], fixed["test"])
        for mode in modes or config["contexts"]:
            print("Fitting", path.name, mode, flush=True)
            key = (path.name, mode)
            stem = output / f"{path.stem}__{mode}"
            dataset = dataset_for(early, mode)
            scores, frozen = fit_and_freeze(dataset, early, config, mode, schedule is not None)
            write_json(stem.with_suffix(".early.json"), scores)
            compare(scores, refs["capped" if "bounded" in mode else "early"].loc[key], key)
            if frozen is None:
                continue
            metadata, arrays = frozen
            replay, _ = score_fixed(dataset, early["train_indices"], early["test_indices"],
                                    metadata, arrays, config)
            compare(replay, scores, f"{key} early coefficient check")
            tail, _ = score_fixed(dataset_for(late, mode), late["train_indices"], late["test_indices"],
                                  metadata, arrays, config)
            write_json(stem.with_suffix(".later.json"), {"metadata": metadata, "later_scores": tail})
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            compare(tail, refs["later"].loc[key], f"{key} later")
