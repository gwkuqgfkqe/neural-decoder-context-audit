# Motor cortical signals predict finger velocity beyond task geometry

Motor cortical spiking-band power improved finger velocity predictions beyond the target, starting position and time within the trial in all 38 recording sessions from one macaque. Giving the decoder the preceding 100 ms of measured finger position reduced the additional neural gain in every session. The study also includes matched-trial replacements, simulations and continuous reaching in two other macaques.

[Article on bioRxiv](https://doi.org/10.64898/2026.08.04.742876) · [Complete code and data](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/releases/download/finger-velocity-2026-11/Finger_Velocity_Code_and_Data.zip) · [Source code, session tables and figure data](Finger_Velocity_Analysis.zip)

## Reproduce the figures and verify the scores

Download and extract the complete code and data archive. Run the following commands from the directory containing its README. Python 3.12 and the package versions in its requirements file provide the tested environment.

    python -m pip install -r requirements.txt
    python article/make_figures.py
    python analysis/finger_and_benchmarks/replay_predictions.py
    python analysis/sensitivity/build_tables.py --analysis-root analysis/sensitivity/inputs --output rebuilt_tables

The first analysis command writes three PDFs to `article/figures/`. The second recomputes held-out scores from 346 saved linear predictions and verifies all 460 penalty selections. The third reconstructs nine sensitivity tables from the saved fit outputs. Give it a new output directory. The smaller source archive contains the software and session tables used for the figures. The complete archive adds the fit records, test predictions and reaching model coefficients.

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
