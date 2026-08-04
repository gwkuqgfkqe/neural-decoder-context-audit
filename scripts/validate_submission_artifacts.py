"""Validate integrity and submission-facing consistency of this package."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def require(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty submission artifact: {path}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token}")


def _assert_finite(value: Any, location: str = "root") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{location}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise AssertionError(f"Non-finite JSON number at {location}")


def load_json(relative: str) -> dict[str, Any]:
    path = ROOT / relative
    require(path)
    value = json.loads(
        path.read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    _assert_finite(value)
    return value


def assert_all_criteria(relative: str) -> None:
    payload = load_json(relative)
    gates = payload.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise AssertionError(f"Missing analysis criteria: {relative}")
    if not payload.get("all_gates_pass") or not all(gates.values()):
        raise AssertionError(f"One or more analysis criteria failed: {relative}")


def check_checksums() -> int:
    checksum_path = ROOT / "CHECKSUMS.sha256"
    require(checksum_path)
    entries: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if relative in entries:
            raise AssertionError(f"Duplicate checksum entry: {relative}")
        entries[relative] = expected
        path = ROOT / relative
        require(path)
        if sha256(path) != expected:
            raise AssertionError(f"Checksum mismatch: {relative}")
    return len(entries)


def main() -> None:
    required = [
        "README.md",
        "REPRODUCE.md",
        "ANALYSIS_PROVENANCE.md",
        "requirements.txt",
        "requirements-original-analysis.txt",
        "pyproject.toml",
        "LICENSE",
        "FROZEN_ARTIFACTS.sha256",
        "data/data_manifest.json",
        "src/neural_evidence/estimators.py",
        "src/neural_evidence/serialization.py",
        "tests/test_estimators.py",
        "tests/test_submission_package.py",
        "scripts/run_synthetic_calibration.py",
        "scripts/run_primary_analyses.py",
        "scripts/run_link_context_ladder.py",
        "scripts/run_link_confirmation.py",
        "scripts/run_nonlinear_seed_sensitivity.py",
        "scripts/build_submission_figures.py",
        "scripts/validate_frozen_artifacts.py",
        "scripts/compare_reproduced_artifacts.py",
        "outputs/primary_analysis/link_confirmation_manifest.json",
        "outputs/confirmation_analysis/link_confirmation_summary.json",
        "submission_source/figure_numbering.json",
        "submission_source/figures/figure5_estimator_sensitivity.pdf",
        "submission_source/figures/figure6_confirmation.pdf",
        "submission_source/figures/figure7_specification_sensitivity.pdf",
        "submission_source/figures/figure8_practical_effects.pdf",
        "submission_source/tables/figure5_estimator_sensitivity_source.csv",
        "submission_source/tables/figure6_confirmation_source.csv",
        "submission_source/tables/figure6_nonlinear_seed_source.csv",
        "submission_source/tables/figure7_specification_sensitivity_source.csv",
        "submission_source/tables/figure8_trajectory_source.csv",
        "submission_source/tables/figure8_practical_effects_source.csv",
    ]
    for relative in required:
        require(ROOT / relative)

    for relative in (
        "outputs/primary_analysis/synthetic_matched_seed_audit.json",
        "outputs/primary_analysis/link_fully_nested_audit.json",
        "outputs/primary_analysis/nlb_fully_nested_audit.json",
        "outputs/confirmation_analysis/link_confirmation_audit.json",
        "outputs/confirmation_analysis/nonlinear_neural_seed_audit.json",
    ):
        assert_all_criteria(relative)

    for path in ROOT.rglob("*.json"):
        if path.name.startswith("._"):
            continue
        relative = path.relative_to(ROOT).as_posix()
        load_json(relative)

    confirmation = load_json(
        "outputs/confirmation_analysis/link_confirmation_summary.json"
    )
    geometry = confirmation["groups"]["geometry_tensor"]
    history = confirmation["groups"]["causal_history"]
    if geometry["positive_sessions"] != 20:
        raise AssertionError("Expected 20/20 positive confirmation geometry gains")
    if geometry["exact_exceeds_replacement_sessions"] != 20:
        raise AssertionError("Expected 20/20 confirmation pairing-control passes")
    if not float(history["mean_gain"]) < float(geometry["mean_gain"]):
        raise AssertionError("Measured-output history did not contract mean gain")

    expected_mapping = {
        "Figure 1": "figure1_method_audit.pdf",
        "Figure 2": "figure2_synthetic_matched_seeds.pdf",
        "Figure 3": "figure3_link_context_ladder.pdf",
        "Figure 4": "figure4_fully_nested_results.pdf",
        "Figure 5": "figure5_estimator_sensitivity.pdf",
        "Figure 6": "figure6_confirmation.pdf",
        "Figure 7": "figure7_specification_sensitivity.pdf",
        "Figure 8": "figure8_practical_effects.pdf",
    }
    mapping = load_json("submission_source/figure_numbering.json")
    if mapping != expected_mapping:
        raise AssertionError("Figure numbering does not match the final manuscript")
    figures = sorted((ROOT / "submission_source" / "figures").glob("figure*.pdf"))
    if [path.name for path in figures] != list(expected_mapping.values()):
        raise AssertionError("Submitted figure files do not match the numbering manifest")

    checksum_count = check_checksums()
    print("Supplementary Software validation: PASS")
    print("Strict JSON and primary/confirmation criteria: PASS")
    print("Figure numbering: PASS (8 vector figures)")
    print(f"Complete checksum inventory: PASS ({checksum_count} files)")


if __name__ == "__main__":
    main()
