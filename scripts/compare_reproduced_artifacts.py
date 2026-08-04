"""Semantic comparison of frozen and independently reproduced artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader


ATOL = 1e-12
RTOL = 1e-12
SUFFIXES = {".csv", ".json", ".npz", ".pdf"}
LEGACY_PATH_MAP = {
    "figures/figure6_estimator_sensitivity.pdf": "figures/figure5_estimator_sensitivity.pdf",
    "figures/figure8_confirmation.pdf": "figures/figure6_confirmation.pdf",
    "figures/figure5_specification_sensitivity.pdf": "figures/figure7_specification_sensitivity.pdf",
    "figures/figure7_practical_effects.pdf": "figures/figure8_practical_effects.pdf",
    "tables/figure8_confirmation_source.csv": "tables/figure6_confirmation_source.csv",
    "tables/figure8_nonlinear_seed_source.csv": "tables/figure6_nonlinear_seed_source.csv",
    "tables/figure7_trajectory_source.csv": "tables/figure8_trajectory_source.csv",
    "submission_source/figures/figure6_estimator_sensitivity.pdf": "submission_source/figures/figure5_estimator_sensitivity.pdf",
    "submission_source/figures/figure8_confirmation.pdf": "submission_source/figures/figure6_confirmation.pdf",
    "submission_source/figures/figure5_specification_sensitivity.pdf": "submission_source/figures/figure7_specification_sensitivity.pdf",
    "submission_source/figures/figure7_practical_effects.pdf": "submission_source/figures/figure8_practical_effects.pdf",
    "submission_source/tables/figure8_confirmation_source.csv": "submission_source/tables/figure6_confirmation_source.csv",
    "submission_source/tables/figure8_nonlinear_seed_source.csv": "submission_source/tables/figure6_nonlinear_seed_source.csv",
    "submission_source/tables/figure7_trajectory_source.csv": "submission_source/tables/figure8_trajectory_source.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    return parser.parse_args()


def _files(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUFFIXES
        and not path.name.startswith("._")
    }


def _assert_csv(reference: Path, candidate: Path) -> None:
    left = pd.read_csv(reference)
    right = pd.read_csv(candidate)
    if list(left.columns) != list(right.columns):
        raise AssertionError("column names or order differ")
    if left.shape != right.shape:
        raise AssertionError(f"shape differs: {left.shape} != {right.shape}")
    pd.testing.assert_frame_equal(
        left,
        right,
        check_dtype=False,
        check_exact=False,
        rtol=RTOL,
        atol=ATOL,
    )


def _load_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda _token: None,
    )


def _assert_json(left: Any, right: Any, location: str = "root") -> None:
    if left is None or right is None:
        if left is not None or right is not None:
            raise AssertionError(f"missing-value mismatch at {location}")
        return
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise AssertionError(f"key mismatch at {location}")
        for key in left:
            _assert_json(left[key], right[key], f"{location}.{key}")
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise AssertionError(f"length mismatch at {location}")
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _assert_json(left_item, right_item, f"{location}[{index}]")
        return
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if not math.isclose(float(left), float(right), rel_tol=RTOL, abs_tol=ATOL):
            raise AssertionError(f"numeric mismatch at {location}: {left} != {right}")
        return
    if left != right:
        raise AssertionError(f"value mismatch at {location}: {left!r} != {right!r}")


def _assert_npz(reference: Path, candidate: Path) -> None:
    with np.load(reference, allow_pickle=False) as left, np.load(
        candidate, allow_pickle=False
    ) as right:
        if list(left.files) != list(right.files):
            raise AssertionError("NPZ key names or order differ")
        for key in left.files:
            left_value = left[key]
            right_value = right[key]
            if left_value.shape != right_value.shape:
                raise AssertionError(f"NPZ shape differs for {key}")
            if np.issubdtype(left_value.dtype, np.number) and np.issubdtype(
                right_value.dtype, np.number
            ):
                np.testing.assert_allclose(
                    left_value,
                    right_value,
                    rtol=RTOL,
                    atol=ATOL,
                    equal_nan=True,
                )
            else:
                np.testing.assert_array_equal(left_value, right_value)


def _assert_pdf(reference: Path, candidate: Path) -> None:
    left = PdfReader(reference)
    right = PdfReader(candidate)
    if len(left.pages) != len(right.pages):
        raise AssertionError("PDF page count differs")
    for index, (left_page, right_page) in enumerate(zip(left.pages, right.pages)):
        left_box = tuple(float(value) for value in left_page.mediabox)
        right_box = tuple(float(value) for value in right_page.mediabox)
        if not np.allclose(left_box, right_box, rtol=0, atol=1e-6):
            raise AssertionError(f"PDF page dimensions differ on page {index + 1}")


def compare_file(reference: Path, candidate: Path) -> None:
    suffix = reference.suffix.lower()
    if suffix == ".csv":
        _assert_csv(reference, candidate)
    elif suffix == ".json":
        _assert_json(_load_json(reference), _load_json(candidate))
    elif suffix == ".npz":
        _assert_npz(reference, candidate)
    elif suffix == ".pdf":
        _assert_pdf(reference, candidate)
    else:
        raise AssertionError(f"Unsupported artifact type: {suffix}")


def main() -> None:
    args = parse_args()
    reference_root = args.reference.resolve()
    candidate_root = args.candidate.resolve()
    reference_files = _files(reference_root)
    candidate_files = _files(candidate_root)
    failures: list[str] = []
    compared = 0
    matched_candidate_paths: set[str] = set()
    for relative, reference in sorted(reference_files.items()):
        candidate_relative = LEGACY_PATH_MAP.get(relative, relative)
        candidate = candidate_files.get(candidate_relative)
        if candidate is None:
            failures.append(f"MISSING {candidate_relative}")
            continue
        try:
            compare_file(reference, candidate)
        except Exception as error:
            failures.append(f"FAIL {relative}: {error}")
        else:
            print(f"PASS {relative} -> {candidate_relative}")
            compared += 1
            matched_candidate_paths.add(candidate_relative)
    extras = sorted(set(candidate_files) - matched_candidate_paths)
    for relative in extras:
        print(f"EXTRA candidate artifact: {relative}")
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"Semantic comparison: PASS ({compared} compared, "
        f"{len(extras)} documented candidate additions)"
    )


if __name__ == "__main__":
    main()
