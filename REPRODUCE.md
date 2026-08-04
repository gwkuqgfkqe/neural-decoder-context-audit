# Reproduce and validate the submitted analyses

Run these commands from the repository or extracted release root with Python
3.12. The
submitted `requirements.txt` is the tested reproduction environment;
`requirements-original-analysis.txt` records the exact environment used to
produce the frozen analysis outputs.

## Validate supplied frozen artifacts without raw recordings

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
export JNE_SOFTWARE_CACHE="$(mktemp -d)"
export XDG_CACHE_HOME="$JNE_SOFTWARE_CACHE"
export MPLCONFIGDIR="$JNE_SOFTWARE_CACHE/matplotlib"

python -m unittest discover -s tests -v
python scripts/validate_frozen_artifacts.py
python scripts/build_submission_figures.py --output reproduced
python scripts/compare_reproduced_artifacts.py \
  --reference submission_source \
  --candidate reproduced
python scripts/validate_submission_artifacts.py
```

The frozen validator is read-only. Rebuilt figures and derived source tables
are written only to `reproduced/`; they never overwrite `outputs/` or
`submission_source/`. The semantic comparator checks CSV, JSON, and NPZ
structure and values using absolute and relative tolerances of `1e-12`. For
PDFs it checks existence, page count, and page dimensions rather than dynamic
metadata or byte-for-byte identity.

## Full end-to-end reproduction from versioned public recordings

Raw recordings are not included. The download command retrieves the versioned
public DANDI assets named in `data/data_manifest.json`.

```bash
python scripts/download_public_data.py --output data/raw --group all

python scripts/run_synthetic_calibration.py \
  --output reproduced/full_analysis/primary \
  --bootstrap 500 \
  --permutations 100

python scripts/run_primary_analyses.py \
  --link data/raw/link \
  --maze data/raw/mc_maze_m/sub-Jenkins_ses-medium_desc-train_behavior+ecephys.nwb \
  --rtt data/raw/mc_rtt/sub-Indy_desc-train_behavior+ecephys.nwb \
  --output reproduced/full_analysis/primary \
  --bootstrap 500 \
  --workers 4

python scripts/run_link_context_ladder.py \
  --link data/raw/link \
  --output reproduced/full_analysis/primary \
  --bootstrap 500 \
  --workers 4

python scripts/download_link_confirmation.py \
  --manifest outputs/primary_analysis/link_confirmation_manifest.json \
  --output data/raw \
  --workers 4

python scripts/run_link_confirmation.py \
  --manifest outputs/primary_analysis/link_confirmation_manifest.json \
  --data data/raw/link_confirmation \
  --output reproduced/full_analysis/confirmation \
  --bootstrap 500 \
  --workers 4

python scripts/run_nonlinear_seed_sensitivity.py \
  --link data/raw/link \
  --maze data/raw/mc_maze_m/sub-Jenkins_ses-medium_desc-train_behavior+ecephys.nwb \
  --rtt data/raw/mc_rtt/sub-Indy_desc-train_behavior+ecephys.nwb \
  --output reproduced/full_analysis/confirmation \
  --workers 4

python scripts/build_submission_figures.py \
  --primary-results reproduced/full_analysis/primary \
  --confirmation-results reproduced/full_analysis/confirmation \
  --output reproduced/full_analysis/submission_source

python scripts/compare_reproduced_artifacts.py \
  --reference outputs/primary_analysis \
  --candidate reproduced/full_analysis/primary
python scripts/compare_reproduced_artifacts.py \
  --reference outputs/confirmation_analysis \
  --candidate reproduced/full_analysis/confirmation
python scripts/compare_reproduced_artifacts.py \
  --reference submission_source \
  --candidate reproduced/full_analysis/submission_source
```

The published confirmation manifest is frozen and should be used for ordinary
reproduction. To independently reconstruct the deterministic selection from
an exported DANDI asset listing, supply the listing explicitly:

```bash
python scripts/build_link_confirmation_manifest.py \
  --asset-list path/to/dandi_001201_assets.json \
  --output reproduced/reconstructed_manifest
```

The full public-data analyses are computationally intensive. They are not
required for read-only validation of the frozen release artifacts.

TLS verification must not be disabled. If the local Python installation lacks
a configured certificate store, supply a verified PEM bundle to the
confirmation downloader with `--ca-bundle PATH`. The downloader checks file
size and SHA-256 digest before analysis.
