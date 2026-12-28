# Motor cortical signals predict finger velocity beyond task geometry

Motor cortical spiking-band power improved finger velocity predictions beyond the target, starting position and time within the trial in all 38 recording sessions from one macaque. Giving the decoder the preceding 100 ms of measured finger position reduced the additional neural gain in every session. The study also includes matched-trial replacements, simulations and continuous reaching in two other macaques.

[Article on bioRxiv](https://doi.org/10.64898/2026.08.04.742876) · [Saved results](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/releases/tag/finger-velocity-2026-11)

## Reproduce the analysis

The December 2026 revision restores fold-specific time caps and the matching inputs for both capped quadratic reaching models. It keeps the November data release and source snapshot intact. Use the corrected estimators in `finger_velocity/` for new fits.

From a checkout of this revision, run the following commands with Python 3.12.

    python prepare_finger_velocity.py analysis_run
    cd analysis_run
    python -m pip install -r requirements.txt
    python analysis/finger_and_benchmarks/replay_predictions.py
    python analysis/sensitivity/build_tables.py --analysis-root analysis/sensitivity/inputs --output rebuilt_tables
    python article/make_figures.py

The preparation step creates a new directory, installs the three corrected Python modules, verifies the November archive and restores the saved results. For offline use, append `--archive PATH/TO/Finger_Velocity_Code_and_Data.zip` to the preparation command. To refit from raw recordings without downloading the saved results, use `--source-only`. From an already prepared directory, start with the requirements step.

The replay checks 460 penalty selections and recomputes scores from 346 saved prediction arrays. Give the sensitivity tables a new output directory. Figure numbers below follow the preprint. The revised manuscript’s supplementary code reproduces its four main and four supplementary figures.

## Refit the capped reaching models

Use a raw recording from the [reaching dataset](https://doi.org/10.5281/zenodo.3854034). For example, with the recording in the working directory, choose new output files and run

    python analysis/reaching/fit_reaching.py loco_20170210_03.mat task_bounded_quadratic task_result.json
    python analysis/reaching/fit_reaching.py loco_20170210_03.mat history_bounded_quadratic history_result.json

Each fit estimates its cap on the corresponding training subset before quadratic expansion. Matched-block distances use the cap learned from the outer training blocks. The revision preserves the trial and block splits, penalty grid, data, and archived predictions.

## Figure data

| Figure | Data in the archive | Unit of comparison |
| --- | --- | --- |
| 1. Finger velocity | `article/data/finger_trace.csv`, `link_development.csv`, `link_confirmation.csv` | Held-out trial or recording session |
| 2. Trial replacement | `article/data/link_confirmation.csv`, `shared_geometry.csv` | Recording session or matched simulation seed |
| 3. Continuous reaching | `article/data/reaching_early.csv`, `reaching_capped.csv`, `reaching_later.csv` | Recording date within one animal |

In the results, `context` denotes the behavioral baseline, `exact` the prediction with neural activity from the same trial, and `replacement` the prediction with activity from a matched trial. Neural gain is the reduction in held-out mean squared error divided by mean test-set variance across the two velocity components. Percentage error reduction uses baseline mean squared error as its denominator. The file `SOURCE_MAP.txt` identifies the inputs and software for each figure and supplementary analysis.

## Refit a finger model or score fixed reaching models

The file `analysis/finger_and_benchmarks/recordings.json` identifies the raw inputs and their relative paths. To refit the geometry-baseline model for the random-target session on 21 September 2022, run:

    python analysis/finger_and_benchmarks/fit_model.py 082cdf52763bfc4e RAW_DIRECTORY new_fit

For the later reaching interval, download the ten Loco recordings named in `analysis/reaching/later_blocks.json`. The following command applies six saved models per recording, for 60 evaluations:

    python analysis/reaching/replay_reaching.py RAW_DIRECTORY

Raw recordings are available from the original investigators. [LINK finger movements](https://doi.org/10.48324/dandi.001201/0.251023.2336) · [MC_Maze](https://doi.org/10.48324/dandi.000139/0.220113.0408) · [MC_RTT](https://doi.org/10.48324/dandi.000129/0.241017.1444) · [Indy and Loco reaching](https://doi.org/10.5281/zenodo.3854034)

The code is distributed under the [BSD 3-Clause License](LICENSE). The [archived implementation for the original preprint](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/tree/v1.0-jne-submission) preserves that paper's results and figure numbering.
