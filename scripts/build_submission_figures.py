"""Build the additive submitted vector figures and figure source data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from neural_evidence.serialization import write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "primary_analysis"
CONFIRMATION_OUTPUT = ROOT / "outputs" / "confirmation_analysis"
REFERENCE_SOURCE = ROOT / "submission_source"
OUTPUT_ROOT = ROOT / "reproduced"
FIGURES = OUTPUT_ROOT / "figures"
TABLES = OUTPUT_ROOT / "tables"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#6F4C9B"
GRAY = "#6E6E6E"
LIGHT_BLUE = "#DCEAF5"
LIGHT_ORANGE = "#F7E1D5"
LIGHT_GREEN = "#DCEFE8"
LIGHT_PURPLE = "#E8E0F0"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild submission figures without touching frozen artifacts."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Separate destination directory for reproduced figures and tables.",
    )
    parser.add_argument(
        "--primary-results",
        type=Path,
        default=OUTPUT,
        help="Primary-analysis results to use as figure inputs.",
    )
    parser.add_argument(
        "--confirmation-results",
        type=Path,
        default=CONFIRMATION_OUTPUT,
        help="Confirmation-analysis results to use as figure inputs.",
    )
    return parser.parse_args()


def _prepare_output(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    protected = (
        (ROOT / "outputs").resolve(),
        OUTPUT.resolve(),
        CONFIRMATION_OUTPUT.resolve(),
        REFERENCE_SOURCE.resolve(),
    )
    if (
        resolved == Path(resolved.anchor)
        or resolved == ROOT.resolve()
        or resolved in ROOT.resolve().parents
    ):
        raise ValueError(f"Unsafe reproduction output directory: {resolved}")
    for directory in protected:
        if resolved == directory or directory in resolved.parents:
            raise ValueError(f"Output may not overlap frozen artifacts: {resolved}")
    if resolved.exists():
        # Removable macOS volumes can remove AppleDouble sidecars together
        # with their primary files; tolerate that harmless race while clearing
        # only the explicitly supplied candidate directory.
        shutil.rmtree(resolved, ignore_errors=True)
    if resolved.exists():
        shutil.rmtree(resolved, ignore_errors=True)
    if resolved.exists():
        raise RuntimeError(f"Could not clear reproduction output: {resolved}")
    (resolved / "figures").mkdir(parents=True)
    (resolved / "tables").mkdir(parents=True)
    return resolved


def _style(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _legend(axis: plt.Axes, **kwargs):
    """Draw a compact, clearly delineated legend that cannot mimic data."""
    legend = axis.legend(
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A6A6A6",
        borderpad=0.45,
        **kwargs,
    )
    legend.get_frame().set_linewidth(0.7)
    return legend


def _save(figure: plt.Figure, stem: str) -> None:
    figure.savefig(
        FIGURES / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"CreationDate": None, "ModDate": None},
    )
    figure.savefig(
        FIGURES / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(figure)


def _box(
    axis: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8.5,
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        linespacing=1.12,
        wrap=True,
    )


def _arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = GRAY,
) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.0,
            color=color,
        )
    )


def figure1_method() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(7.5, 7.0))
    for axis in axes.flat:
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.axis("off")

    axis = axes[0, 0]
    axis.set_title("(a) Three predictive questions", loc="left", fontweight="bold")
    _box(axis, (0.02, 0.69), 0.21, 0.16, "$X$\nneural", facecolor=LIGHT_BLUE, edgecolor=BLUE)
    _box(axis, (0.37, 0.69), 0.27, 0.16, "$\\widehat Y_X$\nneural only", facecolor="white", edgecolor=BLUE)
    _box(axis, (0.76, 0.69), 0.22, 0.16, "$Y$\noutcome", facecolor="white", edgecolor=GRAY)
    _arrow(axis, (0.255, 0.77), (0.345, 0.77), color=BLUE)
    _arrow(axis, (0.665, 0.77), (0.735, 0.77), color=BLUE)
    _box(axis, (0.02, 0.40), 0.21, 0.16, "$C$\ncontext", facecolor=LIGHT_ORANGE, edgecolor=ORANGE)
    _box(axis, (0.37, 0.40), 0.27, 0.16, "$\\widehat m_Y(C)$\ncontext only", facecolor="white", edgecolor=ORANGE)
    _arrow(axis, (0.255, 0.48), (0.345, 0.48), color=ORANGE)
    _arrow(axis, (0.665, 0.48), (0.735, 0.48), color=ORANGE)
    _box(
        axis,
        (0.02, 0.07),
        0.96,
        0.20,
        "$\\widehat Y=\\widehat m_Y(C)+\\widehat h\\{X-\\widehat m_X(C)\\}$\n"
        "context + residual-neural correction",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=7.7,
    )

    axis = axes[0, 1]
    axis.set_title("(b) Fully nested grouped validation", loc="left", fontweight="bold")
    _box(axis, (0.03, 0.74), 0.31, 0.14, "Outer train\nwhole trials", facecolor=LIGHT_BLUE, edgecolor=BLUE, fontsize=7.8)
    _box(axis, (0.66, 0.74), 0.31, 0.14, "Outer test\nonce only", facecolor=LIGHT_ORANGE, edgecolor=ORANGE, fontsize=7.8)
    _arrow(axis, (0.365, 0.81), (0.635, 0.81))
    _box(axis, (0.02, 0.44), 0.26, 0.18, "Nuisance-fold\ntraining trials", facecolor="white", edgecolor=BLUE, fontsize=6.5)
    _box(axis, (0.37, 0.44), 0.26, 0.18, "Inner grouped\npenalty selection", facecolor=LIGHT_PURPLE, edgecolor=PURPLE, fontsize=6.5)
    _box(axis, (0.72, 0.44), 0.26, 0.18, "Held nuisance fold\nOOF residuals", facecolor="white", edgecolor=GREEN, fontsize=6.5)
    _arrow(axis, (0.305, 0.53), (0.345, 0.53), color=PURPLE)
    _arrow(axis, (0.655, 0.53), (0.695, 0.53), color=GREEN)
    _box(
        axis,
        (0.12, 0.13),
        0.76,
        0.18,
        "Fit residual learner on concatenated\nout-of-fold training residuals",
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        fontsize=7.1,
    )
    _arrow(axis, (0.85, 0.405), (0.76, 0.345), color=GREEN)
    axis.text(
        0.50,
        0.035,
        "Outer-test outcomes never enter fitting, scaling, or selection",
        ha="center",
        fontsize=6.8,
        color=GRAY,
    )

    axis = axes[1, 0]
    axis.set_title("(c) Correct pairing versus trial replacement", loc="left", fontweight="bold")
    _box(axis, (0.02, 0.63), 0.45, 0.23, "Correct trial $t$\n$\\widehat m_Y(C_t)$\n$+\\widehat h[X_t-\\widehat m_X(C_t)]$", facecolor=LIGHT_GREEN, edgecolor=GREEN, fontsize=6.8)
    _box(axis, (0.53, 0.63), 0.45, 0.23, "Replace $t\\leftarrow s$\n$\\widehat m_Y(C_t)$\n$+\\widehat h[X_s-\\widehat m_X(C_s)]$", facecolor=LIGHT_PURPLE, edgecolor=PURPLE, fontsize=6.8)
    _box(
        axis,
        (0.05, 0.13),
        0.90,
        0.30,
        "$s\\ne t$; same condition\n"
        "Source selected using context only\n"
        "Training-fitted scale; source residualized with $C_s$",
        facecolor="white",
        edgecolor=GRAY,
        fontsize=6.6,
    )
    _arrow(axis, (0.25, 0.602), (0.34, 0.458), color=GREEN)
    _arrow(axis, (0.75, 0.602), (0.66, 0.458), color=PURPLE)

    axis = axes[1, 1]
    axis.set_title("(d) Interpretation boundary", loc="left", fontweight="bold")
    labels = [
        ("Predictive, not causal", LIGHT_ORANGE, ORANGE),
        ("Model-family relative", LIGHT_BLUE, BLUE),
        ("Declared-context relative", LIGHT_GREEN, GREEN),
        ("Split and information-boundary relative", LIGHT_PURPLE, PURPLE),
    ]
    for index, (label, face, edge) in enumerate(labels):
        _box(
            axis,
            (0.07, 0.74 - index * 0.18),
            0.86,
            0.12,
            label,
            facecolor=face,
            edgecolor=edge,
            fontsize=7.4,
        )
    axis.text(
        0.50,
        0.055,
        "Report the full specification,\nnot one scalar score",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        linespacing=1.15,
    )
    figure.subplots_adjust(left=0.055, right=0.985, top=0.96, bottom=0.045, wspace=0.28, hspace=0.30)
    _save(figure, "figure1_method_audit")


def figure2_synthetic() -> None:
    frame = pd.read_csv(OUTPUT / "synthetic_matched_seed_metrics.csv")
    order = ["template_only", "weak", "strong"]
    labels = ["Template only", "Weak", "Strong"]
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 6.6))
    rng = np.random.default_rng(20260802)
    for position, regime in enumerate(order):
        values = frame.loc[frame.regime == regime, "exact_gain"].to_numpy()
        jitter = rng.uniform(-0.07, 0.07, size=len(values))
        axes[0].scatter(
            position + jitter,
            values,
            s=28,
            facecolor="white",
            edgecolor=BLUE,
            linewidth=1.0,
            zorder=2,
        )
        axes[0].plot(
            [position - 0.16, position + 0.16],
            [np.median(values)] * 2,
            color=ORANGE,
            linewidth=2.2,
            zorder=3,
        )
    axes[0].set_xticks(range(3), labels)
    axes[0].set_ylabel(r"Context-conditional neural gain $\Delta R^2$")
    axes[0].set_title("(a) Matched generator seeds separate regime from realization", loc="left")
    axes[0].axhline(0, color="black", linewidth=0.8)

    columns = [
        ("exact_gain", "Correct trial", GREEN, "o"),
        ("replacement_gain", "Nearest replacement", PURPLE, "s"),
        ("permutation_gain_mean", "Within-condition permutation", ORANGE, "^"),
    ]
    width = 0.20
    for column_index, (column, label, color, marker) in enumerate(columns):
        offset = (column_index - 1) * width
        means = []
        lows = []
        highs = []
        for regime in order:
            values = frame.loc[frame.regime == regime, column].to_numpy()
            means.append(values.mean())
            lows.append(np.quantile(values, 0.025))
            highs.append(np.quantile(values, 0.975))
        axes[1].errorbar(
            np.arange(3) + offset,
            means,
            yerr=[np.asarray(means) - lows, np.asarray(highs) - means],
            marker=marker,
            linestyle="none",
            color=color,
            capsize=3,
            label=label,
        )
    axes[1].set_xticks(range(3), labels)
    axes[1].set_ylabel(r"Context-conditional neural gain $\Delta R^2$")
    axes[1].set_title("(b) Pair-breaking controls remove injected trial signal", loc="left")
    axes[1].axhline(0, color="black", linewidth=0.8)
    _legend(
        axes[1],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        borderaxespad=0.0,
        fontsize=7.0,
        columnspacing=1.2,
        handletextpad=0.6,
    )
    for axis in axes:
        _style(axis)
    figure.tight_layout(h_pad=1.5, rect=(0, 0.055, 1, 1))
    _save(figure, "figure2_synthetic_matched_seeds")


def _link_ladder() -> pd.DataFrame:
    raw = pd.read_csv(OUTPUT / "link_fully_nested_ladder_metrics.csv")
    order = ["phase_only", "condition_phase", "geometry_additive", "geometry_tensor", "causal_history"]
    rng = np.random.default_rng(20260802)
    rows = []
    for level, context in enumerate(order):
        selected = raw[raw.context_mode == context]
        paired = selected.pivot(index="date", columns="task", values="exact_gain")
        differences = (paired["RD"] - paired["CO"]).to_numpy()
        bootstrap = []
        for _ in range(10000):
            bootstrap.append(rng.choice(differences, len(differences), replace=True).mean())
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        for task in ("CO", "RD"):
            task_frame = selected[selected.task == task]
            rows.append(
                {
                    "level": level,
                    "context_mode": context,
                    "task": task,
                    "context_r2": task_frame.context_r2.mean(),
                    "delta_innovation_r2": task_frame.exact_gain.mean(),
                    "rd_minus_co_delta": differences.mean(),
                    "rd_minus_co_ci_low": low,
                    "rd_minus_co_ci_high": high,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(
        TABLES / "link_fully_nested_ladder.csv",
        index=False,
        lineterminator="\n",
    )
    return frame


def figure3_context_ladder() -> None:
    frame = _link_ladder()
    context_order = ["phase_only", "condition_phase", "geometry_additive", "geometry_tensor", "causal_history"]
    labels = ["Phase", "Direction\n× phase", "+ Geometry", "Geometry\n× phase", "+ Output\nhistory"]
    figure, axes = plt.subplots(3, 1, figsize=(6.4, 8.8))
    for task, color, marker, style in [("CO", BLUE, "o", "-"), ("RD", ORANGE, "s", "--")]:
        selected = frame[frame.task == task].set_index("context_mode").loc[context_order]
        axes[0].plot(range(5), selected.context_r2, color=color, marker=marker, linestyle=style, label=task)
        axes[1].plot(range(5), selected.delta_innovation_r2, color=color, marker=marker, linestyle=style, label=task)
    co = frame[frame.task == "CO"].set_index("context_mode").loc[context_order]
    axes[2].errorbar(
        range(5),
        co.rd_minus_co_delta,
        yerr=[co.rd_minus_co_delta - co.rd_minus_co_ci_low, co.rd_minus_co_ci_high - co.rd_minus_co_delta],
        color=PURPLE,
        marker="D",
        capsize=3,
    )
    for axis in axes:
        axis.set_xticks(range(5), labels)
        _style(axis)
    axes[0].set_ylabel("Context-only $R^2$")
    axes[0].set_title("(a) Each context defines a different baseline", loc="left")
    _legend(axes[0], loc="best")
    axes[1].set_ylabel(r"Context-conditional neural gain $\Delta R^2$")
    axes[1].set_title("(b) Gain contracts from about 0.30 to 0.008-0.010", loc="left")
    axes[1].axhline(0, color="black", linewidth=0.8)
    inset = axes[1].inset_axes([0.58, 0.50, 0.38, 0.38])
    for task, color, marker, style in [("CO", BLUE, "o", "-"), ("RD", ORANGE, "s", "--")]:
        selected = frame[frame.task == task].set_index("context_mode").loc[["geometry_tensor", "causal_history"]]
        inset.plot([0, 1], selected.delta_innovation_r2, color=color, marker=marker, linestyle=style)
    inset.set_xticks([0, 1], ["Geometry", "+ history"], fontsize=6.5)
    inset.set_ylim(0, 0.024)
    inset.set_title("Low-gain range", fontsize=6.8)
    inset.tick_params(axis="both", labelsize=6.5)
    inset.set_facecolor("white")
    inset.patch.set_alpha(0.96)
    axes[2].set_ylabel("RD - CO gain")
    axes[2].set_title("(c) The descriptive task contrast changes with specification", loc="left")
    axes[2].axhline(0, color="black", linewidth=0.8)
    figure.tight_layout(h_pad=1.3)
    _save(figure, "figure3_link_context_ladder")


def _primary_link() -> pd.DataFrame:
    frame = pd.read_csv(OUTPUT / "link_fully_nested_metrics.csv")
    return frame[frame.outer_seed == 20260726].copy()


def figure4_fully_nested() -> None:
    link = _primary_link()
    nonlinear = pd.read_csv(OUTPUT / "link_nonlinear_neural_metrics.csv")
    nlb = pd.read_csv(OUTPUT / "nlb_fully_nested_metrics.csv")
    nlb = nlb[nlb.estimator_seed == 20260726]
    nlb_nonlinear = pd.read_csv(OUTPUT / "nlb_nonlinear_neural_metrics.csv")
    figure, axes = plt.subplots(3, 1, figsize=(6.4, 8.9))
    selected = link[link.context_mode == "geometry_tensor"]
    for signal, marker, face in [("SpikingBandPower", "o", BLUE), ("ThresholdCrossings", "s", "white")]:
        signal_frame = selected[selected.signal == signal]
        axes[0].scatter(
            signal_frame.context_r2,
            signal_frame.exact_gain,
            marker=marker,
            facecolor=face,
            edgecolor=BLUE,
            alpha=0.85,
            label="SBP" if signal == "SpikingBandPower" else "TCR",
        )
    axes[0].set_xlabel("Context-only $R^2$")
    axes[0].set_ylabel(r"Fully nested neural gain $\Delta R^2$")
    axes[0].set_title("(a) Fully nested correction remains positive on average", loc="left")
    axes[0].axhline(0, color="black", linewidth=0.8)
    _legend(axes[0], loc="upper right", title="Neural signal")

    positions = np.arange(4)
    configs = [
        ("SpikingBandPower", "geometry_tensor", "SBP\ngeometry"),
        ("SpikingBandPower", "causal_history", "SBP\n+ history"),
        ("ThresholdCrossings", "geometry_tensor", "TCR\ngeometry"),
        ("ThresholdCrossings", "causal_history", "TCR\n+ history"),
    ]
    exact_means = []
    replacement_means = []
    for signal, context, _ in configs:
        values = link[(link.signal == signal) & (link.context_mode == context)]
        exact_means.append(values.exact_gain.mean())
        replacement_means.append(values.replacement_gain.mean())
    axes[1].bar(positions - 0.17, exact_means, width=0.34, color=GREEN, edgecolor="black", label="Correct trial")
    axes[1].bar(positions + 0.17, replacement_means, width=0.34, color=PURPLE, edgecolor="black", hatch="//", label="Replacement")
    axes[1].set_xticks(positions, [label for _, _, label in configs])
    axes[1].set_ylabel(r"Mean gain $\Delta R^2$")
    axes[1].set_title("(b) Source-context replacement reverses the residual correction", loc="left")
    axes[1].axhline(0, color="black", linewidth=0.8)
    _legend(axes[1], ncol=2, loc="best")

    dataset_order = ["MC_Maze", "MC_RTT"]
    x = np.arange(2)
    linear = [nlb[nlb.dataset == dataset].exact_gain.iloc[0] for dataset in dataset_order]
    nonlinear_values = [nlb_nonlinear[nlb_nonlinear.dataset == dataset].nonlinear_gain.iloc[0] for dataset in dataset_order]
    replacement = [nlb[nlb.dataset == dataset].replacement_gain.iloc[0] for dataset in dataset_order]
    axes[2].bar(x - 0.24, linear, width=0.24, color=BLUE, edgecolor="black", label="Nested linear")
    axes[2].bar(x, nonlinear_values, width=0.24, color=ORANGE, edgecolor="black", label="Neural RFF")
    axes[2].bar(x + 0.24, replacement, width=0.24, color=PURPLE, edgecolor="black", hatch="//", label="Replacement")
    axes[2].set_xticks(x, ["MC_Maze\ntemplate", "MC_RTT\n+ history"])
    axes[2].set_ylabel(r"Gain $\Delta R^2$")
    axes[2].set_title("(c) NLB conclusions persist across neural estimators", loc="left")
    axes[2].axhline(0, color="black", linewidth=0.8)
    _legend(axes[2], ncol=1, loc="upper left", fontsize=7.0)
    for axis in axes:
        _style(axis)
    figure.tight_layout(h_pad=1.4)
    _save(figure, "figure4_fully_nested_results")


def figure7_specification_sensitivity() -> None:
    robustness = pd.read_csv(REFERENCE_SOURCE / "tables" / "robustness.csv")
    link = pd.read_csv(OUTPUT / "link_fully_nested_metrics.csv")
    figure, axes = plt.subplots(3, 1, figsize=(6.4, 8.8))
    source_rows: list[dict[str, object]] = []
    lead = robustness[robustness.analysis == "lead"].copy()
    lead["value"] = pd.to_numeric(lead["value"])
    for task, color, marker, style in [("CO", BLUE, "o", "-"), ("RD", ORANGE, "s", "--")]:
        values = lead[lead.task == task].sort_values("value")
        axes[0].plot(values.value, values.delta, color=color, marker=marker, linestyle=style, label=task)
        for row in values.itertuples(index=False):
            source_rows.append(
                {
                    "panel": "temporal_offset",
                    "series": task,
                    "specification": str(row.value),
                    "value": float(row.delta),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                }
            )
    axes[0].set_xlabel("Neural/output temporal offset (ms)")
    axes[0].set_ylabel(r"Gain $\Delta R^2$")
    axes[0].set_title("(a) Retrospective temporal-offset sensitivity", loc="left")
    axes[0].axhline(0, color="black", linewidth=0.8)
    _legend(axes[0], loc="best")

    for task, color, marker, style in [("CO", BLUE, "o", "-"), ("RD", ORANGE, "s", "--")]:
        means = []
        for seed in (20260726, 20260727, 20260728):
            values = link[(link.outer_seed == seed) & (link.signal == "SpikingBandPower") & (link.context_mode == "geometry_tensor") & (link.task == task)]
            means.append(values.exact_gain.mean())
            source_rows.append(
                {
                    "panel": "split_refit",
                    "series": task,
                    "specification": str(seed),
                    "value": float(means[-1]),
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                }
            )
        axes[1].plot(range(3), means, color=color, marker=marker, linestyle=style, label=task)
    axes[1].set_xticks(range(3), ["Seed 1", "Seed 2", "Seed 3"])
    axes[1].set_ylabel(r"Fully nested mean gain $\Delta R^2$")
    axes[1].set_title("(b) Whole-trial split and refitting sensitivity", loc="left")
    axes[1].axhline(0, color="black", linewidth=0.8)
    _legend(axes[1], loc="best")

    capacity = robustness[robustness.analysis == "capacity"]
    order = ["Linear geometry", "Quadratic geometry", "Linear + history", "Quadratic + history"]
    for signal, offset, color, marker in [("SBP", -0.08, GREEN, "o"), ("TCR", 0.08, PURPLE, "s")]:
        values = capacity[capacity.task == signal].set_index("value").loc[order]
        axes[2].errorbar(
            np.arange(4) + offset,
            values.task_difference,
            yerr=[values.task_difference - values.ci_low, values.ci_high - values.task_difference],
            color=color,
            marker=marker,
            capsize=3,
            label=signal,
        )
        for specification, row in values.iterrows():
            source_rows.append(
                {
                    "panel": "context_capacity",
                    "series": signal,
                    "specification": specification,
                    "value": float(row.task_difference),
                    "ci_low": float(row.ci_low),
                    "ci_high": float(row.ci_high),
                }
            )
    axes[2].set_xticks(np.arange(4), ["Linear\ngeometry", "Quadratic\ngeometry", "Linear\n+ history", "Quadratic\n+ history"])
    axes[2].set_ylabel("RD - CO gain")
    axes[2].set_title("(c) Context capacity changes the descriptive task contrast", loc="left")
    axes[2].axhline(0, color="black", linewidth=0.8)
    _legend(axes[2], loc="best")
    for axis in axes:
        _style(axis)
    pd.DataFrame(source_rows).to_csv(
        TABLES / "figure7_specification_sensitivity_source.csv",
        index=False,
        lineterminator="\n",
    )
    figure.tight_layout(h_pad=1.35)
    _save(figure, "figure7_specification_sensitivity")


def figure5_estimator_sensitivity() -> None:
    legacy = pd.read_csv(
        REFERENCE_SOURCE / "tables" / "estimator_sensitivity_link.csv"
    )
    nested = _primary_link()
    nonlinear = pd.read_csv(OUTPUT / "link_nonlinear_neural_metrics.csv")
    legacy_nlb = pd.read_csv(
        REFERENCE_SOURCE / "tables" / "estimator_sensitivity_nlb.csv"
    )
    nlb = pd.read_csv(OUTPUT / "nlb_fully_nested_metrics.csv")
    nlb = nlb[nlb.estimator_seed == 20260726]
    nlb_nonlinear = pd.read_csv(OUTPUT / "nlb_nonlinear_neural_metrics.csv")
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 7.2))
    source_rows: list[dict[str, object]] = []
    configs = [
        ("SpikingBandPower", "geometry_tensor", "SBP\ngeometry"),
        ("SpikingBandPower", "causal_history", "SBP\n+ history"),
        ("ThresholdCrossings", "geometry_tensor", "TCR\ngeometry"),
        ("ThresholdCrossings", "causal_history", "TCR\n+ history"),
    ]
    methods = [
        ("Nested linear", BLUE, "o"),
        ("Block penalties", ORANGE, "s"),
        ("Nonlinear context", GREEN, "^"),
        ("Neural RFF", PURPLE, "D"),
    ]
    offsets = np.linspace(-0.24, 0.24, len(methods))
    for offset, (method, color, marker) in zip(offsets, methods):
        means = []
        for signal, context, label in configs:
            if method == "Nested linear":
                values = nested[(nested.signal == signal) & (nested.context_mode == context)].exact_gain
            elif method == "Block penalties":
                values = legacy[(legacy.signal == signal) & (legacy.context_mode == context)].block_ridge_delta_block_r2
            elif method == "Nonlinear context":
                values = legacy[(legacy.signal == signal) & (legacy.context_mode == context)].rff_context_delta_innovation_r2
            elif signal == "SpikingBandPower":
                values = nonlinear[(nonlinear.signal == signal) & (nonlinear.context_mode == context)].nonlinear_gain
            else:
                values = pd.Series(dtype=float)
            mean_value = values.mean() if len(values) else np.nan
            means.append(mean_value)
            source_rows.append(
                {
                    "panel": "LINK",
                    "group": label.replace("\n", " "),
                    "method": method,
                    "value": mean_value,
                }
            )
        axes[0].plot(np.arange(4) + offset, means, linestyle="none", marker=marker, color=color, label=method)
    axes[0].set_xticks(np.arange(4), [label for _, _, label in configs])
    axes[0].set_ylabel(r"Mean gain $\Delta R^2$")
    axes[0].set_title("(a) LINK estimator-family sensitivity", loc="left")
    axes[0].axhline(0, color="black", linewidth=0.8)
    _legend(axes[0], ncol=2, fontsize=7.0, columnspacing=0.9, loc="best")

    dataset_order = ["MC_Maze", "MC_RTT"]
    x = np.arange(2)
    width = 0.19
    for index, (method, color, _) in enumerate(methods):
        values = []
        for dataset in dataset_order:
            if method == "Nested linear":
                values.append(nlb[nlb.dataset == dataset].exact_gain.iloc[0])
            elif method == "Block penalties":
                values.append(legacy_nlb[legacy_nlb.dataset == dataset].block_ridge_delta_block_r2.iloc[0])
            elif method == "Nonlinear context":
                values.append(legacy_nlb[legacy_nlb.dataset == dataset].rff_context_delta_innovation_r2.iloc[0])
            else:
                values.append(nlb_nonlinear[nlb_nonlinear.dataset == dataset].nonlinear_gain.iloc[0])
            source_rows.append(
                {
                    "panel": "NLB",
                    "group": dataset,
                    "method": method,
                    "value": values[-1],
                }
            )
        axes[1].bar(x + (index - 1.5) * width, values, width=width, color=color, edgecolor="black", label=method)
    axes[1].set_xticks(x, ["MC_Maze\ntemplate", "MC_RTT\n+ history"])
    axes[1].set_ylabel(r"Gain $\Delta R^2$")
    axes[1].set_title("(b) NLB estimator-family sensitivity", loc="left")
    axes[1].axhline(0, color="black", linewidth=0.8)
    _legend(axes[1], ncol=2, fontsize=7.0, columnspacing=0.9, loc="best")
    for axis in axes:
        _style(axis)
    pd.DataFrame(source_rows).to_csv(
        TABLES / "figure5_estimator_sensitivity_source.csv",
        index=False,
        lineterminator="\n",
    )
    figure.tight_layout(h_pad=1.5)
    _save(figure, "figure5_estimator_sensitivity")


def figure8_practical_effects() -> None:
    link = _primary_link()
    geometry = link[(link.signal == "SpikingBandPower") & (link.context_mode == "geometry_tensor")].copy()
    geometry = geometry.sort_values(["exact_gain", "date", "task"]).reset_index(drop=True)
    median_row = geometry.iloc[(len(geometry) - 1) // 2]
    source = np.load(
        OUTPUT
        / "link_prediction_source_data"
        / f"{median_row.date}_{median_row.task}_sbp_geometry.npz"
    )
    improvement = source["per_trial_context_mse"] - source["per_trial_exact_mse"]
    ordering = np.lexsort((source["test_indices"], improvement))
    trial_position = int(ordering[(len(ordering) - 1) // 2])
    trial_index = int(source["test_indices"][trial_position])
    behavior = source["behavior"][trial_position]
    context_prediction = source["context_prediction"][trial_position]
    exact = source["exact_prediction"][trial_position]
    replacement = source["replacement_prediction"][trial_position]
    time_ms = np.arange(len(behavior)) * 20

    figure, axes = plt.subplots(3, 1, figsize=(6.4, 8.5))
    for component, linestyle in [(0, "-"), (1, "--")]:
        axes[0].plot(time_ms, behavior[:, component], color="black", linestyle=linestyle, label=f"Truth component {component + 1}")
        axes[0].plot(time_ms, context_prediction[:, component], color=ORANGE, linestyle=linestyle, alpha=0.85, label=f"Context component {component + 1}")
    axes[0].set_ylabel("Released velocity units")
    axes[0].set_title(f"(a) Prespecified median-improvement trial: {median_row.date} {median_row.task}, trial {trial_index}", loc="left")
    axes[0].text(
        0.985,
        0.965,
        "black: truth   orange: context\nsolid: component 1   dashed: component 2",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "#A6A6A6", "linewidth": 0.6, "alpha": 0.94, "pad": 2.2},
    )

    for component, linestyle in [(0, "-"), (1, "--")]:
        axes[1].plot(time_ms, behavior[:, component], color="black", linestyle=linestyle, label=f"Truth component {component + 1}")
        axes[1].plot(time_ms, exact[:, component], color=GREEN, linestyle=linestyle, alpha=0.9, label=f"Correct trial component {component + 1}")
        axes[1].plot(time_ms, replacement[:, component], color=PURPLE, linestyle=linestyle, alpha=0.65, label=f"Replacement component {component + 1}")
    axes[1].set_xlabel("Time from analysis-window start (ms)")
    axes[1].set_ylabel("Released velocity units")
    axes[1].set_title("(b) Correct pairing and replacement predictions", loc="left")
    axes[1].text(
        0.985,
        0.965,
        "black: truth   green: correct   purple: replacement\n"
        "solid: component 1   dashed: component 2",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        linespacing=1.25,
        bbox={"facecolor": "white", "edgecolor": "#A6A6A6", "linewidth": 0.6, "alpha": 0.94, "pad": 2.2},
    )

    groups = []
    labels = []
    for signal, context, label in [
        ("SpikingBandPower", "geometry_tensor", "SBP\ngeometry"),
        ("SpikingBandPower", "causal_history", "SBP\n+ history"),
        ("ThresholdCrossings", "geometry_tensor", "TCR\ngeometry"),
        ("ThresholdCrossings", "causal_history", "TCR\n+ history"),
    ]:
        groups.append(link[(link.signal == signal) & (link.context_mode == context)].mse_reduction_percent.to_numpy())
        labels.append(label)
    parts = axes[2].violinplot(groups, showmedians=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(LIGHT_BLUE)
        body.set_edgecolor(BLUE)
        body.set_alpha(0.9)
    parts["cmedians"].set_color(ORANGE)
    for position, values in enumerate(groups, start=1):
        axes[2].scatter(np.full(len(values), position), values, s=13, facecolor="white", edgecolor=BLUE, alpha=0.75)
    axes[2].set_xticks(range(1, 5), labels)
    axes[2].set_ylabel("MSE reduction (%)")
    axes[2].set_title("(c) Practical magnitude across LINK sessions", loc="left")
    axes[2].axhline(0, color="black", linewidth=0.8)
    for axis in axes:
        _style(axis)
    source_rows = []
    for index in range(len(behavior)):
        source_rows.append(
            {
                "date": median_row.date,
                "task": median_row.task,
                "trial_index": trial_index,
                "time_ms": int(time_ms[index]),
                "truth_1": behavior[index, 0],
                "truth_2": behavior[index, 1],
                "context_1": context_prediction[index, 0],
                "context_2": context_prediction[index, 1],
                "exact_1": exact[index, 0],
                "exact_2": exact[index, 1],
                "replacement_1": replacement[index, 0],
                "replacement_2": replacement[index, 1],
            }
        )
    pd.DataFrame(source_rows).to_csv(
        TABLES / "figure8_trajectory_source.csv",
        index=False,
        lineterminator="\n",
    )
    magnitude = link[
        link.context_mode.isin(("geometry_tensor", "causal_history"))
    ][
        [
            "date",
            "task",
            "signal",
            "context_mode",
            "mse_reduction_percent",
            "context_rmse",
            "exact_rmse",
        ]
    ].sort_values(["signal", "context_mode", "date", "task"])
    magnitude.to_csv(
        TABLES / "figure8_practical_effects_source.csv",
        index=False,
        lineterminator="\n",
    )
    figure.tight_layout(h_pad=1.35)
    _save(figure, "figure8_practical_effects")


def figure6_confirmation() -> None:
    confirmation = pd.read_csv(CONFIRMATION_OUTPUT / "link_confirmation_metrics.csv")
    confirmation = confirmation.sort_values(["task", "date", "context_mode"])
    nonlinear_link = pd.read_csv(
        CONFIRMATION_OUTPUT / "link_nonlinear_neural_seed_metrics.csv"
    )
    nonlinear_nlb = pd.read_csv(
        CONFIRMATION_OUTPUT / "nlb_nonlinear_neural_seed_metrics.csv"
    )

    figure, axes = plt.subplots(3, 1, figsize=(6.4, 8.7))

    wide = confirmation.pivot(
        index=["task", "date", "asset_id"],
        columns="context_mode",
        values="exact_gain",
    ).reset_index()
    wide = wide.sort_values(["task", "date"]).reset_index(drop=True)
    positions = np.arange(len(wide))
    for position, row in wide.iterrows():
        axes[0].plot(
            [position, position],
            [row.geometry_tensor, row.causal_history],
            color="#B3B3B3",
            linewidth=0.8,
            zorder=1,
        )
    axes[0].scatter(
        positions,
        wide.geometry_tensor,
        s=27,
        marker="o",
        facecolor=BLUE,
        edgecolor="white",
        linewidth=0.5,
        label="Geometry × phase",
        zorder=3,
    )
    axes[0].scatter(
        positions,
        wide.causal_history,
        s=27,
        marker="s",
        facecolor=ORANGE,
        edgecolor="white",
        linewidth=0.5,
        label="+ measured-output history",
        zorder=3,
    )
    axes[0].axvline(9.5, color="#A6A6A6", linewidth=0.8, linestyle=":")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks([4.5, 14.5], ["CO (10 sessions)", "RD (10 sessions)"])
    axes[0].set_ylabel(r"Neural gain $\Delta R^2$")
    axes[0].set_title(
        "(a) Untouched sessions reproduce context-dependent contraction",
        loc="left",
    )
    _legend(axes[0], loc="upper right", fontsize=7.0)

    geometry = confirmation[confirmation.context_mode == "geometry_tensor"]
    for task, color, marker in [("CO", BLUE, "o"), ("RD", ORANGE, "s")]:
        selected = geometry[geometry.task == task]
        axes[1].scatter(
            selected.exact_gain,
            selected.replacement_gain,
            s=35,
            marker=marker,
            facecolor=color,
            edgecolor="white",
            linewidth=0.5,
            label=task,
            zorder=3,
        )
    lower = min(geometry.exact_gain.min(), geometry.replacement_gain.min()) - 0.003
    upper = max(geometry.exact_gain.max(), geometry.replacement_gain.max()) + 0.003
    axes[1].plot([lower, upper], [lower, upper], color=GRAY, linestyle="--", linewidth=0.9)
    axes[1].set_xlim(lower, upper)
    axes[1].set_ylim(lower, upper)
    axes[1].set_xlabel(r"Correct-trial gain $\Delta R^2$")
    axes[1].set_ylabel(r"Replacement gain $\Delta R^2$")
    axes[1].set_title(
        "(b) Correct pairing exceeds replacement in all 20 sessions",
        loc="left",
    )
    _legend(axes[1], loc="upper left", title="Task")

    seeds = np.asarray(sorted(nonlinear_link.rff_seed.unique()))
    seed_positions = np.arange(len(seeds))
    series = []
    geometry_nonlinear = nonlinear_link[
        nonlinear_link.context_mode == "geometry_tensor"
    ]
    for task, color, marker in [("CO", BLUE, "o"), ("RD", ORANGE, "s")]:
        values = [
            geometry_nonlinear[
                (geometry_nonlinear.task == task)
                & (geometry_nonlinear.rff_seed == seed)
            ].nonlinear_gain.mean()
            for seed in seeds
        ]
        series.append((f"LINK {task}", values, color, marker, "-"))
    for dataset, color, marker, linestyle in [
        ("MC_Maze", GREEN, "^", "--"),
        ("MC_RTT", PURPLE, "D", "-."),
    ]:
        values = [
            nonlinear_nlb[
                (nonlinear_nlb.dataset == dataset)
                & (nonlinear_nlb.rff_seed == seed)
            ].nonlinear_gain.iloc[0]
            for seed in seeds
        ]
        series.append((dataset, values, color, marker, linestyle))
    for label, values, color, marker, linestyle in series:
        axes[2].plot(
            seed_positions,
            values,
            color=color,
            marker=marker,
            linestyle=linestyle,
            label=label,
        )
    axes[2].set_xticks(seed_positions, ["Seed 1", "Seed 2", "Seed 3"])
    axes[2].set_ylabel(r"Neural-RFF gain $\Delta R^2$")
    axes[2].set_title(
        "(c) Qualitative nonlinear conclusions persist across maps",
        loc="left",
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    _legend(axes[2], loc="center", ncol=2, fontsize=7.0)

    for axis in axes:
        _style(axis)
    confirmation.to_csv(
        TABLES / "figure6_confirmation_source.csv",
        index=False,
        lineterminator="\n",
    )
    pd.concat(
        [
            nonlinear_link.assign(source_dataset="LINK"),
            nonlinear_nlb.assign(source_dataset="NLB"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(
        TABLES / "figure6_nonlinear_seed_source.csv",
        index=False,
        lineterminator="\n",
    )
    figure.tight_layout(h_pad=1.45)
    _save(figure, "figure6_confirmation")


def date_cluster_summary() -> pd.DataFrame:
    link = _primary_link()
    rng = np.random.default_rng(20260802)
    rows = []
    for signal in ("SpikingBandPower", "ThresholdCrossings"):
        for context in ("geometry_tensor", "causal_history"):
            selected = link[(link.signal == signal) & (link.context_mode == context)]
            dates = np.asarray(sorted(selected.date.unique()))
            boot = []
            for _ in range(10000):
                sampled_dates = rng.choice(dates, size=len(dates), replace=True)
                sampled = pd.concat([selected[selected.date == date] for date in sampled_dates], ignore_index=True)
                boot.append(sampled.exact_gain.mean())
            rows.append(
                {
                    "signal": signal,
                    "context_mode": context,
                    "n_sessions": len(selected),
                    "n_dates": len(dates),
                    "mean_gain": selected.exact_gain.mean(),
                    "date_cluster_ci_low": np.quantile(boot, 0.025),
                    "date_cluster_ci_high": np.quantile(boot, 0.975),
                    "mean_replacement_gain": selected.replacement_gain.mean(),
                    "mean_context_rmse": selected.context_rmse.mean(),
                    "mean_exact_rmse": selected.exact_rmse.mean(),
                    "mean_mse_reduction_percent": selected.mse_reduction_percent.mean(),
                    "positive_sessions": int((selected.exact_gain > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    global OUTPUT, CONFIRMATION_OUTPUT, OUTPUT_ROOT, FIGURES, TABLES
    args = parse_args()
    OUTPUT = args.primary_results.expanduser().resolve()
    CONFIRMATION_OUTPUT = args.confirmation_results.expanduser().resolve()
    OUTPUT_ROOT = _prepare_output(args.output)
    FIGURES = OUTPUT_ROOT / "figures"
    TABLES = OUTPUT_ROOT / "tables"

    # Some published source tables are inputs to figure construction rather
    # than outputs of a raw-data rerun. Copy them into the isolated candidate
    # tree before regenerating every derived table and figure.
    for source in sorted((REFERENCE_SOURCE / "tables").glob("*")):
        if source.is_file() and not source.name.startswith("._"):
            shutil.copy2(source, TABLES / source.name)
    shutil.copy2(
        REFERENCE_SOURCE / "figure_numbering.json",
        OUTPUT_ROOT / "figure_numbering.json",
    )

    # Add every primary and confirmation machine-readable result used by the
    # figures. These copies remain inside the isolated candidate tree.
    for source in [
        "synthetic_matched_seed_metrics.csv",
        "link_fully_nested_metrics.csv",
        "link_fully_nested_ladder_metrics.csv",
        "link_nonlinear_neural_metrics.csv",
        "nlb_fully_nested_metrics.csv",
        "nlb_nonlinear_neural_metrics.csv",
    ]:
        (TABLES / source).write_bytes((OUTPUT / source).read_bytes())
    for source in [
        "link_confirmation_metrics.csv",
        "link_nonlinear_neural_seed_metrics.csv",
        "nlb_nonlinear_neural_seed_metrics.csv",
    ]:
        (TABLES / source).write_bytes((CONFIRMATION_OUTPUT / source).read_bytes())
    date_cluster_summary().to_csv(
        TABLES / "link_date_cluster_summary.csv",
        index=False,
        lineterminator="\n",
    )
    figure1_method()
    figure2_synthetic()
    figure3_context_ladder()
    figure4_fully_nested()
    figure5_estimator_sensitivity()
    figure6_confirmation()
    figure7_specification_sensitivity()
    figure8_practical_effects()
    summary = {
        "synthetic": json.loads((OUTPUT / "synthetic_matched_seed_audit.json").read_text())["summary"],
        "link": json.loads((OUTPUT / "link_fully_nested_audit.json").read_text())["groups"],
        "nlb": json.loads((OUTPUT / "nlb_fully_nested_audit.json").read_text()),
        "confirmation": json.loads(
            (CONFIRMATION_OUTPUT / "link_confirmation_summary.json").read_text()
        ),
        "nonlinear_seed_sensitivity": json.loads(
            (CONFIRMATION_OUTPUT / "nonlinear_neural_seed_summary.json").read_text()
        ),
    }
    write_json(OUTPUT_ROOT / "results_summary.json", summary)


if __name__ == "__main__":
    main()
