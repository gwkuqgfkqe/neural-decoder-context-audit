"""Tie the plotting inputs and reported nested estimates to the analysis archive."""
import json

import numpy as np
import pandas as pd


def check_inputs(source, submission):
    data = source / "article/data"
    inputs = source / "analysis/sensitivity/inputs"
    special = {
        "link_model_family_metrics.csv": inputs / "model_family/link",
        "replacement_pool_metrics.csv": inputs / "feature_and_matching/replacement_pool",
    }
    plot = submission / "data"
    copies = [p for p in plot.glob("*.csv") if p.name not in ("date_intervals.csv", "timing.csv")]
    if len(copies) != 12:
        raise ValueError("Expected 12 original analysis CSVs")
    for csv in copies:
        if csv.read_bytes() != (special.get(csv.name, data) / csv.name).read_bytes():
            raise ValueError(f"Different input data in {csv.name}")
    timing = pd.read_csv(plot / "timing.csv")
    leads = pd.concat([pd.read_csv(inputs / f"robust_link_causal_lead{lead}/session_metrics.csv")
                       for lead in (0, 40, 80, 120)])
    keys = ["date", "task", "neural_lead_ms"]
    pd.testing.assert_frame_equal(timing.set_index(keys).sort_index(),
                                  leads[timing.columns].set_index(keys).sort_index(),
                                  check_exact=False, atol=1e-12, rtol=1e-12)
    # The submitted S1 script checks date contrasts and permutation p values.
    # The paired bootstrap endpoints in date_intervals.csv are published inputs.


def check_nested(source):
    root = source / "analysis/finger_and_benchmarks"
    data = source / "article/data"
    jobs = json.loads((root / "fits.json").read_text())
    lookup = {}
    for j in jobs:
        c = j["config"]
        key = (c["dataset"], c["model"], c.get("file"), c.get("signal"), c.get("context_mode"),
               c["seed"], c.get("rff_seed"), c.get("regime"))
        if key in lookup:
            raise ValueError(f"Duplicated model configuration: {key}")
        lookup[key] = j["id"]
    seen = set()
    for table in ("link_development", "link_confirmation", "link_ladder", "injected_signal",
                  "link_nonlinear_seeds", "benchmark", "benchmark_nonlinear_seeds"):
        for row in pd.read_csv(data / f"{table}.csv").to_dict("records"):
            rff = "rff_seed" in row
            key = (row.get("dataset", "synthetic" if table == "injected_signal" else "LINK"),
                   "rff" if rff else "linear", row.get("file"),
                   row.get("signal", "SpikingBandPower" if table == "link_ladder" else None),
                   row.get("context_mode"), row.get("outer_seed", row.get("estimator_seed", row.get("seed", 20260726))),
                   row.get("rff_seed"), row.get("regime"))
            fit_id = lookup[key]
            seen.add(fit_id)
            metrics = json.loads((root / f"fits/{fit_id}.json").read_text())["metrics"]
            columns = ["context_r2", "train_trials", "test_trials", "innovation_alpha"]
            if rff:
                columns += ["nonlinear_gain", "nonlinear_replacement_gain", "nonlinear_exact_r2"]
            else:
                columns += ["exact_gain", "replacement_gain", "exact_r2", "exact_gain_ci_low", "exact_gain_ci_high"]
            np.testing.assert_allclose([row[k] for k in columns], [metrics[k] for k in columns],
                                       rtol=1e-11, atol=1e-11, err_msg=f"{table}: {fit_id}")
    if len(seen) != 460 or seen != set(lookup.values()):
        raise ValueError("Some fits are missing from the analysis tables")
    trace = pd.read_csv(data / "finger_trace.csv")
    with np.load(root / "predictions/082cdf52763bfc4e.npz") as pred:
        index, = np.flatnonzero(pred["test_indices"] == 123)
        np.testing.assert_array_equal(trace.time_ms, np.arange(25) * 20)
        for key, column in (("behavior", "observed"), ("context_prediction", "baseline"),
                            ("exact_prediction", "full")):
            np.testing.assert_allclose(pred[key][index, :, 0], trace[column], atol=1e-9, rtol=1e-7)
    print("Verified the Fig. 1 trial and the mapping of all 460 fits to analysis tables.")
