"""Build the six JNM supplementary tables from protocol settings and unrounded scores."""
import csv
from pathlib import Path

import pandas as pd

SIGNALS = {"SBP": "SpikingBandPower", "TCR": "ThresholdCrossings"}
MODES = ["geometry_tensor", "causal_history"]
SEED = 20260726


def number(x, digits):
    return f"{x:.{digits}f}".replace("-", "−")


def limits(values):
    lo, hi = int(values.min()), int(values.max())
    return str(lo) if lo == hi else f"{lo}–{hi}"


def samples(data):
    yield ["Recording", "Velocity target", "Training/test units", "Bins per unit",
           "Neural history (channels × bins)", "Lead (ms)", "Baseline inputs"]
    link = pd.concat([pd.read_csv(data / f"link_{p}.csv") for p in ("development", "confirmation")])
    bench = pd.read_csv(data / "benchmark.csv")
    early = pd.read_csv(data / "reaching_early.csv")
    later = pd.read_csv(data / "reaching_later.csv")
    # Targets, window sizes, leads and predictor dimensions are design parameters.
    for name, frame, target, unit, bins, history, lead, inputs in [
        ("LINK", link, "Finger", "trials", 25, "96 × 8", 0, "141, 151"),
        ("MC_Maze", bench[bench.dataset == "MC_Maze"], "Hand", "trials", 40, "152 × 5", 80, "258, 268"),
        ("MC_RTT", bench[bench.dataset == "MC_RTT"], "Finger", "blocks", 21, "130 × 5", 80, "2, 6, 14"),
        ("Indy, early", early[early.animal == "indy"], "Cursor", "blocks", 90, "96 × 5", 80, "5, 15"),
        ("Loco, early", early[early.animal == "loco"], "Cursor", "blocks", 90, "96 × 5", 80, "5, 15"),
        ("Loco, later", later, "Cursor", "blocks", 90, "96 × 5", 80, "5, 15"),
    ]:
        counts = f"{limits(frame.train_trials)}/{limits(frame.test_trials)} {unit}"
        yield [name, target, counts, bins, history, lead, inputs]


def geometry(data, inputs):
    yield ["Signal", "Geometry terms", "CO geometry", "CO history", "RD geometry", "RD history"]
    link = pd.read_csv(data / "link_development.csv")
    for terms in ("Linear", "Quadratic"):
        for label, signal in SIGNALS.items():
            frames = []
            if terms == "Linear":
                sub = link[(link.outer_seed == SEED) & (link.signal == signal)]
                column = "exact_gain"
                frames = [sub[sub.context_mode == mode] for mode in MODES]
            else:
                column = "delta_innovation_r2"
                for mode in ("geometry", "causal_history"):
                    folder = f"robust_link_{mode}_quadratic_{label.lower()}"
                    frames.append(pd.read_csv(inputs / folder / "session_metrics.csv"))
            row = [label, terms]
            for task in ("CO", "RD"):
                for frame in frames:
                    group = frame[frame.task == task]
                    if len(group) != 9 or group.date.nunique() != 9:
                        raise ValueError(f"Unpaired dates in S3: {label}, {terms}, {task}")
                    row.append(number(group[column].mean(), 5))
            yield row


def nonlinear(data, inputs):
    yield ["Recording and signal", "Nonlinear baseline", "Nonlinear neural correction"]
    baseline = pd.read_csv(inputs / "feature_and_matching/rff/rff_sensitivity_metrics.csv")
    link = pd.read_csv(data / "link_nonlinear_seeds.csv")
    bench = pd.read_csv(data / "benchmark_nonlinear_seeds.csv")

    def span(frame, group, measure, digits, n, size):
        means = frame.groupby(group)[measure].agg(["mean", "count"])
        if len(means) != n or not (means["count"] == size).all():
            raise ValueError(f"Unexpected S4 sample sizes for {measure}")
        return " to ".join(number(v, digits) for v in (means["mean"].min(), means["mean"].max()))

    def base(frame, size):
        return span(frame, "configuration", "delta_innovation_r2", 5, 5, size)

    def correction(frame, size):
        return span(frame, "rff_seed", "nonlinear_gain", 6, 3, size)

    for label, signal in SIGNALS.items():
        for task in ("CO", "RD"):
            b = baseline[(baseline.signal == signal) & (baseline.task == task)]
            c = link[(link.task == task) & (link.context_mode == "geometry_tensor") & (link.signal == signal)]
            yield [f"LINK {label}, {task}", base(b, 9), correction(c, 9) if label == "SBP" else "—"]
    yield ["LINK SBP, history", "—", correction(link[link.context_mode == "causal_history"], 18)]
    for name in ("MC_Maze", "MC_RTT"):
        yield [name, base(baseline[baseline.dataset == name], 1), correction(bench[bench.dataset == name], 1)]


def benchmark(data, inputs):
    yield ["Recording", "Baseline", "Baseline R²", "Exploratory gain", "Exploratory replacement",
           "Nested gain", "95% CI for nested gain"]
    exploratory = pd.read_csv(inputs / "final_nlb_context_ladder/metrics.csv").set_index(["dataset", "context_mode"])
    fits = pd.read_csv(data / "benchmark.csv")
    nested = fits[fits.estimator_seed == SEED].set_index("dataset")
    for dataset, mode, name, tested in [
        ("MC_Maze", "template", "Template", True),
        ("MC_Maze", "causal_history", "Template + history", False),
        ("MC_RTT", "target_only", "Target", False),
        ("MC_RTT", "task_state", "Task state", False),
        ("MC_RTT", "causal_history", "Position history", True),
    ]:
        e = exploratory.loc[dataset, mode]
        gain = interval = "—"
        if tested:
            m = nested.loc[dataset]
            gain = number(m.exact_gain, 6)
            interval = f"[{number(m.exact_gain_ci_low, 6)}, {number(m.exact_gain_ci_high, 6)}]"
        yield [dataset, name, number(e.context_r2, 4), number(e.delta_innovation_r2, 5),
               number(e.delta_innovation_r2_context_matched, 5), gain, interval]


def reaching(counts):
    yield ["Animal, interval", "Model", "Positive gain (T/H)", "Same-block advantage (T/H)",
           "Full R² < 0 (T/H)", "Gain higher for T than H"]
    for r in pd.read_csv(counts).itertuples():
        model = "Capped quadratic" if r.model == "bounded_quadratic" else r.model.title()
        yield [f"{r.animal.title()}, {r.period}", model, f"{r.positive_task}/{r.positive_history}",
               f"{r.advantage_task}/{r.advantage_history}", f"{r.negative_R2_task}/{r.negative_R2_history}",
               r.gain_task_above_history]


def build(source, counts, destination):
    data = source / "article/data"
    inputs = source / "analysis/sensitivity/inputs"
    with Path(__file__).with_name("protocol.csv").open(encoding="utf-8", newline="") as f:
        protocol = list(csv.reader(f))
    tables = (samples(data), protocol, geometry(data, inputs), nonlinear(data, inputs),
              benchmark(data, inputs), reaching(counts))
    destination.mkdir()
    for index, rows in enumerate(tables, 1):
        with (destination / f"Table_S{index}.csv").open("x", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
