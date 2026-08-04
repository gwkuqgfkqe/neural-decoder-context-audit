# Neural Decoder Context Audit

This archive supports the manuscript “A Context-Conditional Audit of
Trial-Pairing-Dependent Neural Gain in Motor-Cortex Decoding.” It contains the
analysis implementation, automated tests, public-data identifiers, split and
fold-scope records, derived machine-readable results, figure/table source data,
and exact reproduction instructions. It contains no raw neural recordings or
confidential data.

## Fixed JNE submission release

The repository accompanies the Journal of Neural Engineering submission. The
tagged release `v1.0-jne-submission` fixes the code, tests, manifests, derived
outputs, and figure/table source data used for the submitted manuscript. The
single release ZIP is a portable copy of the same validated package.

## Contents

- `src/neural_evidence/`: estimators, public-data loaders, and strict
  serialization helpers
- `scripts/`: download, analysis, isolated figure rebuild, semantic comparison,
  and frozen-artifact validation entry points
- `tests/`: estimator, nesting, split, replacement, manifest, protocol, and
  submission-package tests
- `outputs/primary_analysis/`: frozen matched-seed, fully nested,
  context-ladder, and prediction-source outputs
- `outputs/confirmation_analysis/`: frozen independent LINK confirmation and
  nonlinear-map sensitivity outputs
- `submission_source/`: submitted vector figures and machine-readable
  figure/table source data
- `data/data_manifest.json`: versioned public assets, sizes, and SHA-256 hashes
- `ANALYSIS_PROVENANCE.md`: development, primary, sensitivity, and confirmation
  provenance
- `REPRODUCE.md`: exact validation and end-to-end commands

## Figure numbering

`submission_source/figure_numbering.json` records the mapping used in the final
manuscript. In particular:

| Manuscript figure | Submitted file |
|---|---|
| Figure 5 | `figure5_estimator_sensitivity.pdf` |
| Figure 6 | `figure6_confirmation.pdf` |
| Figure 7 | `figure7_specification_sensitivity.pdf` |
| Figure 8 | `figure8_practical_effects.pdf` |

The filenames describe the final manuscript numbering; the plotted values and
graphics are unchanged from the frozen submission figures.

## Validation without raw recordings

Run from the repository or extracted release root:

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

`validate_frozen_artifacts.py` is read-only and checks the submitted frozen
artifacts against `FROZEN_ARTIFACTS.sha256`. The figure builder deletes and
writes only the explicitly supplied candidate directory. It never writes to
`outputs/` or `submission_source/`. The semantic comparator checks table
structure and numerical values with strict tolerances and checks PDF page
counts and dimensions while ignoring dynamic PDF metadata. The `reproduced/`
directory is a local validation output and is not part of the submitted ZIP.

## Python environments

The frozen analyses were produced in Python 3.12.12 with the exact versions in
`requirements-original-analysis.txt`, including NumPy 2.4.0. That file is
retained only as an analysis-provenance record.

The submitted reproduction environment is Python 3.12 with the versions in
`requirements.txt`, including NumPy 2.3.5. The unit tests, read-only frozen
artifact validation, isolated figure rebuild, and semantic comparison were
run in a clean environment before packaging. Their results are documented in
the accompanying final software validation report. This compatibility
environment does not change any submitted analysis result.

## Terminology boundary

The internal identifier `causal_history` is a legacy configuration name. It
denotes lag-matched measured-output history and carries no causal
interpretation. The manuscript and supplement use the scientific term
“lag-matched measured-output history.” The legacy identifier is retained in
frozen outputs to avoid altering result keys or analysis configuration.

## License and data rights

The software and original repository documentation are released under the
BSD 3-Clause License in `LICENSE`. The public DANDI datasets remain subject to
their original licenses, including the CC BY 4.0 terms identified in the
manuscript. This repository does not redistribute raw neural recordings.
