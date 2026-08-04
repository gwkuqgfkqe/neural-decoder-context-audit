"""Offline integrity tests for the fixed JNE submission release."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import tempfile
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
IGNORED_PARTS = {
    ".git",
    ".venv",
    ".cache",
    ".pytest_cache",
    "__pycache__",
    "reproduced",
}


def ignored_package_path(path: Path) -> bool:
    """Return whether a generated or environment path is outside the package audit."""
    relative = path.relative_to(ROOT)
    return (
        path.name.startswith("._")
        or path.suffix == ".pyc"
        or any(part in IGNORED_PARTS for part in relative.parts)
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package_files() -> set[str]:
    paths = set()
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if ignored_package_path(path) or relative.as_posix() == "CHECKSUMS.sha256":
            continue
        paths.add(relative.as_posix())
    return paths


class SubmissionPackageTests(unittest.TestCase):
    def test_all_json_is_strict_and_finite(self) -> None:
        def reject(token: str) -> None:
            raise ValueError(token)

        def visit(value: object) -> None:
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
            elif isinstance(value, float):
                self.assertTrue(math.isfinite(value))

        for path in ROOT.rglob("*.json"):
            if ignored_package_path(path):
                continue
            value = json.loads(
                path.read_text(encoding="utf-8"), parse_constant=reject
            )
            visit(value)

    def test_no_absolute_local_paths(self) -> None:
        markers = (
            "/" + "private" + "/" + "tmp",
            "/" + "Users" + "/",
            "/" + "Volumes" + "/",
            "C:" + "\\" + "Users" + "\\",
            "G:" + "\\",
        )
        text_suffixes = {".md", ".py", ".toml", ".txt", ".json", ".csv"}
        for path in ROOT.rglob("*"):
            if (
                not path.is_file()
                or ignored_package_path(path)
                or path.suffix.lower() not in text_suffixes
                or path == Path(__file__).resolve()
            ):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for marker in markers:
                self.assertNotIn(marker, text, str(path.relative_to(ROOT)))

    def test_confirmation_manifest_has_20_unique_assets(self) -> None:
        manifest = json.loads(
            (ROOT / "outputs/primary_analysis/link_confirmation_manifest.json")
            .read_text(encoding="utf-8")
        )
        selected = manifest["selected"]
        identifiers = [row["asset_id"] for row in selected]
        digests = [row["sha256"] for row in selected]
        self.assertEqual(len(selected), 20)
        self.assertEqual(len(set(identifiers)), 20)
        self.assertEqual(len(set(digests)), 20)
        for digest in digests:
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_confirmation_manifest_does_not_overlap_development_set(self) -> None:
        confirmation = json.loads(
            (ROOT / "outputs/primary_analysis/link_confirmation_manifest.json")
            .read_text(encoding="utf-8")
        )
        development = json.loads(
            (ROOT / "data/data_manifest.json").read_text(encoding="utf-8")
        )
        confirmation_ids = {row["asset_id"] for row in confirmation["selected"]}
        development_ids = {row["asset_id"] for row in development["link"]}
        self.assertTrue(confirmation_ids.isdisjoint(development_ids))

    def test_confirmation_manifest_sha256_matches(self) -> None:
        manifest = ROOT / "outputs/primary_analysis/link_confirmation_manifest.json"
        audit = json.loads(
            (ROOT / "outputs/confirmation_analysis/link_confirmation_audit.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(sha256(manifest), audit["source_manifest_sha256"])

    def test_current_figure_numbering_matches_manuscript(self) -> None:
        expected = {
            "Figure 1": "figure1_method_audit.pdf",
            "Figure 2": "figure2_synthetic_matched_seeds.pdf",
            "Figure 3": "figure3_link_context_ladder.pdf",
            "Figure 4": "figure4_fully_nested_results.pdf",
            "Figure 5": "figure5_estimator_sensitivity.pdf",
            "Figure 6": "figure6_confirmation.pdf",
            "Figure 7": "figure7_specification_sensitivity.pdf",
            "Figure 8": "figure8_practical_effects.pdf",
        }
        mapping = json.loads(
            (ROOT / "submission_source/figure_numbering.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(mapping, expected)
        actual = sorted(
            path.name
            for path in (ROOT / "submission_source/figures").glob("figure*.pdf")
        )
        self.assertEqual(actual, list(expected.values()))

    def test_rebuild_writes_only_to_separate_directory(self) -> None:
        builder = load_script("build_submission_figures.py")
        protected = [ROOT / "outputs", ROOT / "submission_source"]
        before = {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for directory in protected
            for path in directory.rglob("*")
            if path.is_file() and not path.name.startswith("._")
        }
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary) / "reproduced"
            prepared = builder._prepare_output(candidate)
            self.assertEqual(prepared, candidate.resolve())
            (prepared / "sentinel.txt").write_text("temporary", encoding="utf-8")
            builder._prepare_output(candidate)
            self.assertFalse((prepared / "sentinel.txt").exists())
        for directory in protected:
            with self.assertRaises(ValueError):
                builder._prepare_output(directory / "forbidden")
        after = {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for directory in protected
            for path in directory.rglob("*")
            if path.is_file() and not path.name.startswith("._")
        }
        self.assertEqual(before, after)

    def test_reproduced_tables_match_reference_with_tolerance(self) -> None:
        comparator = load_script("compare_reproduced_artifacts.py")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            reference = directory / "reference.csv"
            candidate = directory / "candidate.csv"
            pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}).to_csv(
                reference, index=False, lineterminator="\n"
            )
            pd.DataFrame(
                {"a": [1.0 + 5e-13, 2.0 - 5e-13], "b": ["x", "y"]}
            ).to_csv(candidate, index=False, lineterminator="\n")
            comparator.compare_file(reference, candidate)
            pd.DataFrame({"a": [1.0, 2.001], "b": ["x", "y"]}).to_csv(
                candidate, index=False, lineterminator="\n"
            )
            with self.assertRaises(AssertionError):
                comparator.compare_file(reference, candidate)

    def test_all_checksum_entries_exist(self) -> None:
        checksum = ROOT / "CHECKSUMS.sha256"
        entries = {}
        for line in checksum.read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            self.assertNotIn(relative, entries)
            path = ROOT / relative
            self.assertTrue(path.is_file(), relative)
            self.assertEqual(sha256(path), expected, relative)
            entries[relative] = expected
        self.assertEqual(set(entries), package_files())

    def test_no_untracked_required_artifacts(self) -> None:
        validator = load_script("validate_frozen_artifacts.py")
        self.assertEqual(
            set(validator.manifest_entries()), validator.artifact_paths()
        )

    def test_no_credentials_or_raw_neural_data_in_package(self) -> None:
        forbidden_suffixes = {".nwb", ".h5", ".hdf5", ".pem", ".key"}
        credential_patterns = (
            re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
            re.compile(r"AKIA[0-9A-Z]{16}"),
            re.compile(r"ghp_[A-Za-z0-9]{30,}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
        )
        for path in ROOT.rglob("*"):
            if not path.is_file() or ignored_package_path(path):
                continue
            self.assertNotIn(path.suffix.lower(), forbidden_suffixes)
            if path.suffix.lower() not in {".md", ".py", ".toml", ".txt", ".json", ".csv"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if path == Path(__file__).resolve():
                continue
            for pattern in credential_patterns:
                self.assertIsNone(pattern.search(text), str(path.relative_to(ROOT)))


if __name__ == "__main__":
    unittest.main()
