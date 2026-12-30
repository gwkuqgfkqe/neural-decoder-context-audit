# Motor cortical signals predict finger velocity beyond task geometry

Motor cortical spiking-band power improved finger velocity predictions beyond the target, starting position and time within the trial in all 38 recording sessions from one macaque. Giving the decoder the preceding 100 ms of measured finger position reduced the additional neural gain in every session. The study also includes matched-trial replacements, simulations and continuous reaching in two other macaques.

[Article on bioRxiv](https://doi.org/10.64898/2026.08.04.742876) · [Saved results](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/releases/tag/finger-velocity-2026-11)

## JNM manuscript · figures, tables and model fitting

[Supplementary_code.zip](jnm/Supplementary_code.zip) is the exact code archive supplied with the revised manuscript. Its SHA-256 is `71d297cb1d771247cf6847f98fc1d25db9c432eb15cab956112e66bdde55a70c`. The manuscript cites [ab0d726cef](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/tree/ab0d726cef12047e0d115dd9d01607630953c7a1) for the fitting code. This revision adds the JNM figure and table workflow to that implementation. The November release, fitting code and recorded results are unchanged.

### Reproduce the paper offline

Start in the repository root with Python 3.12. The following commands use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\activate`. Install Liberation Sans for the same label spacing as in the submitted figures. The scripts fall back to Arial or DejaVu Sans.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python jnm/reproduce.py ../jnm-paper
```

After installation, this command needs no network access or raw recordings. Choose a new output directory for each run. It verifies the archive, unpacks the analysis and submitted code into separate folders, runs all five submitted scripts and checks the contents of all six tables. The outputs under `../jnm-paper/` are:

- `submission/Fig1.pdf` through `Fig4.pdf` and `submission/FigS1.pdf` through `FigS4.pdf`, plus 600 dpi PNG previews. See `submission/README.md` for each panel and `submission/legends.json` for captions and alternative text.
- `tables/Table_S1.csv` through `Table_S6.csv`, with the headings, row order and displayed precision of the manuscript. Open the UTF-8 files as text to preserve paired counts such as 10/10.
- `link_summary.txt`, `submission/estimator_summary.csv` and `s6_counts.csv` for the session contrasts, estimator comparisons and full-precision sign checks.
- `source/` for the original analysis, including the corrected fold-specific time caps.

| Figure | Data and calculation |
| --- | --- |
| 1A–D | The prediction windows are schematic. The velocity trace comes from held-out trial 123 on 21 September 2022, fit `082cdf52763bfc4e`. |
| 2A–F | Pair the geometry and position-history fits within each of 18 development and 20 confirmation sessions. Panels E–F use the separate single-validation-split estimator comparison. |
| 3A–C | Compare the original and matched trials in the confirmation set and the two geometry bases for each of ten simulation seeds. |
| 4A–B | Compare early linear gains in Indy and Loco, then later errors from the fixed capped quadratic Loco models. |
| S1A–C | Use 90 estimates across five baselines. Recompute paired date means and all 512 sign assignments. The 95% interval endpoints come from `date_intervals.csv` (Dataset 1, D04). The original resampling draws were not archived. |
| S2A–B | Compare leads of 0, 40, 80 and 120 ms on the same 320–820 ms velocity window. |
| S3A–C | Compare five matched trial ranks in the development sessions and three injected-signal conditions for each of ten seeds. |
| S4A–B | Compare capped and uncapped quadratic models on 249 later blocks per Loco date, using the original coefficients. |

| Table | How the entries are obtained |
| --- | --- |
| S1 | Read train/test counts from the LINK, benchmark and reaching score files. Combine them with the targets, dimensions and time windows specified by the protocol. |
| S2 | Copy the prespecified fitting and resampling rules from [protocol.csv](jnm/protocol.csv). This is a methods table. |
| S3 | Average linear and quadratic neural gains across nine dates per task, signal and baseline. |
| S4 | Take the range of the means across five nonlinear baseline configurations or three nonlinear correction seeds. |
| S5 | Combine the five exploratory benchmark fits with the two prespecified nested estimates and their test intervals. |
| S6 | Run the submitted `table_s6.py` on unrounded scores for all three animal/interval combinations. Pair task and history counts by date. |

### Replay the saved fits

```bash
python jnm/reproduce.py ../jnm-audit --audit
```

This also generates the figures and tables. It downloads the [saved results](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/releases/tag/finger-velocity-2026-11), verifies the release checksum, checks 460 penalty selections, replays 346 held-out prediction arrays, matches the 460 fits to the analysis tables, checks the Fig. 1 trial and rebuilds nine sensitivity tables. The 114 random-feature fits have scores and selection records but no archived prediction arrays. For an offline audit, replace `--audit` with `--archive /path/to/Finger_Velocity_Code_and_Data.zip`.

### Train and test from public recordings

Use the `../jnm-audit/source` directory created above. The downloader checks file sizes and published checksums against [recordings.json](jnm/recordings.json). It reuses verified files. Raw recordings and new model outputs stay outside the checkout.

**One held-out LINK example.** This trains the geometry model used for Fig. 1, including nested penalty selection.

```bash
python jnm/fetch_recordings.py ../jnm-raw --file sub-Monkey-N_ses-20220921_obj-iknmjb_ecephys.nwb
python jnm/refit.py ../jnm-audit/source ../jnm-raw ../jnm-example --fit 082cdf52763bfc4e
```

**Main LINK comparison.** These commands fit both baselines on every session. Each model uses the original training trials and evaluates the same held-out trials as its archived counterpart.

```bash
python jnm/fetch_recordings.py ../jnm-raw --group link link_confirmation
python jnm/refit.py ../jnm-audit/source ../jnm-raw ../jnm-primary --part primary
```

**Full training and evaluation.** The complete download comprises 60 public recordings (16.82 GB). Allow additional space for predictions and intermediate results. Full refitting is computationally intensive. The default uses one worker. Use `--workers 2` on the refit command to run up to two independent jobs concurrently where supported.

```bash
python jnm/fetch_recordings.py ../jnm-raw --group all
python jnm/fetch_recordings.py ../jnm-raw --group all --check-only
python jnm/refit.py ../jnm-audit/source ../jnm-raw ../jnm-refit --part all
```

To run one analysis, replace `all` in the last command with a part below and give it a fresh output directory.

| Part | Inputs and outputs |
| --- | --- |
| `primary` | 76 paired LINK fits. The file `nested/comparison.csv` lists the session, baseline, gain and difference from the archive for each fit. |
| `nested` | All 460 jobs in `source/analysis/finger_and_benchmarks/fits.json`, including the primary fits. Use `LINK`, `MC_Maze`, `MC_RTT` or `synthetic` for a single dataset. Each job has a separate directory under `nested/`. |
| `shared` | The 20 shared-geometry simulation fits for Fig. 3B–C, with results in `shared_geometry_output/results.json`. Like `synthetic`, this requires no recordings. |
| `sensitivity` | The exploratory benchmark ladder, timing and quadratic controls, estimator families, matched-trial ranks and random-feature settings in `sensitivity/`. Requires the `link`, `mc_maze_m` and `mc_rtt` download groups. |
| `d05` | Reproduce the five exploratory gain intervals in Dataset 1, D05, using the two benchmark recordings. See the resampling details below. |
| `reaching` | Six early models per recording, 120 fits in total. For the ten Loco dates, the script freezes the early coefficients, verifies their early scores and evaluates 60 later predictions. Outputs are in `reaching/`. |

The nested refit checks the split and replacement indices exactly for linear fits. It compares floating-point predictions and scores with numerical tolerances. The reaching checks use the early, capped and later score files. The sensitivity scripts write fresh estimates for comparison with `source/analysis/sensitivity/inputs/`. The paper figures always read the submitted estimates, keeping refits separate from published values.

**Exploratory benchmark intervals (D05).** Table S2 specifies 1,000 draws for exploratory benchmark estimates. With the same held-out samples and seed, 2,000 draws reproduce all ten archived endpoints in D05 at the reported precision. Both runs give the same point estimates. The `sensitivity` command keeps the 1,000-draw setting. The separate `d05` command reconstructs and checks the archived intervals in `d05_2000_draws/metrics.csv`. The `all` command runs both. The nested intervals in Table S5 use 500 draws.

```bash
python jnm/fetch_recordings.py ../jnm-raw --group mc_maze_m mc_rtt
python jnm/refit.py ../jnm-audit/source ../jnm-raw ../jnm-d05 --part d05
```

**One reaching example.** The first analysis fits a new model and tests it on both intervals. The second scores the six archived models on the later blocks without fitting.

```bash
python jnm/fetch_recordings.py ../jnm-raw --file loco_20170210_03.mat
python jnm/refit.py ../jnm-audit/source ../jnm-raw ../jnm-loco --part reaching --recording loco_20170210_03.mat --context task_bounded_quadratic
python ../jnm-audit/source/analysis/reaching/replay_reaching.py ../jnm-raw/reaching --recording loco_20170210_03.mat
```

## Earlier analysis and preprint figures

The remaining sections use the preprint figure numbers. Run the JNM commands above from the repository root. The commands below that start with `python analysis/` or `python article/` run inside the prepared analysis directory.

### Reproduce the analysis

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

### Refit the capped reaching models

Use a raw recording from the [reaching dataset](https://doi.org/10.5281/zenodo.3854034). For example, with the recording in the working directory, choose new output files and run

    python analysis/reaching/fit_reaching.py loco_20170210_03.mat task_bounded_quadratic task_result.json
    python analysis/reaching/fit_reaching.py loco_20170210_03.mat history_bounded_quadratic history_result.json

Each fit estimates its cap on the corresponding training subset before quadratic expansion. Matched-block distances use the cap learned from the outer training blocks. The revision preserves the trial and block splits, penalty grid, data, and archived predictions.

### Figure data

| Figure | Data in the archive | Unit of comparison |
| --- | --- | --- |
| 1. Finger velocity | `article/data/finger_trace.csv`, `link_development.csv`, `link_confirmation.csv` | Held-out trial or recording session |
| 2. Trial replacement | `article/data/link_confirmation.csv`, `shared_geometry.csv` | Recording session or matched simulation seed |
| 3. Continuous reaching | `article/data/reaching_early.csv`, `reaching_capped.csv`, `reaching_later.csv` | Recording date within one animal |

In the results, `context` denotes the behavioral baseline, `exact` the prediction with neural activity from the same trial, and `replacement` the prediction with activity from a matched trial. Neural gain is the reduction in held-out mean squared error divided by mean test-set variance across the two velocity components. Percentage error reduction uses baseline mean squared error as its denominator. The file `SOURCE_MAP.txt` identifies the inputs and software for each figure and supplementary analysis.

### Refit a finger model or score fixed reaching models

The file `analysis/finger_and_benchmarks/recordings.json` identifies the raw inputs and their relative paths. To refit the geometry-baseline model for the random-target session on 21 September 2022, run:

    python analysis/finger_and_benchmarks/fit_model.py 082cdf52763bfc4e RAW_DIRECTORY new_fit

For the later reaching interval, download the ten Loco recordings named in `analysis/reaching/later_blocks.json`. The following command applies six saved models per recording, for 60 evaluations:

    python analysis/reaching/replay_reaching.py RAW_DIRECTORY

Raw recordings are available from the original investigators. [LINK finger movements](https://doi.org/10.48324/dandi.001201/0.251023.2336) · [MC_Maze](https://doi.org/10.48324/dandi.000139/0.220113.0408) · [MC_RTT](https://doi.org/10.48324/dandi.000129/0.241017.1444) · [Indy and Loco reaching](https://doi.org/10.5281/zenodo.3854034)

The code is distributed under the [BSD 3-Clause License](LICENSE). The [archived implementation for the original preprint](https://github.com/gwkuqgfkqe/neural-decoder-context-audit/tree/v1.0-jne-submission) preserves that paper's results and figure numbering.
