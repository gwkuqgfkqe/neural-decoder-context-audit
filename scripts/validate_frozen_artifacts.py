"""Read-only SHA-256 validation of submitted scientific artifacts."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "FROZEN_ARTIFACTS.sha256"
ARTIFACT_DIRECTORIES = (ROOT / "outputs", ROOT / "submission_source")
ARTIFACT_SUFFIXES = {".csv", ".json", ".npz", ".pdf"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_paths() -> set[str]:
    paths: set[str] = set()
    for directory in ARTIFACT_DIRECTORIES:
        for path in directory.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower() in ARTIFACT_SUFFIXES
                and not path.name.startswith("._")
            ):
                paths.add(path.relative_to(ROOT).as_posix())
    return paths


def manifest_entries() -> dict[str, str]:
    if not MANIFEST.is_file():
        raise AssertionError("FROZEN_ARTIFACTS.sha256 is missing")
    entries: dict[str, str] = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        if relative in entries:
            raise AssertionError(f"Duplicate frozen checksum entry: {relative}")
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise AssertionError(f"Unsafe frozen checksum path: {relative}")
        entries[relative] = expected
    return entries


def main() -> None:
    entries = manifest_entries()
    actual_paths = artifact_paths()
    if set(entries) != actual_paths:
        missing = sorted(actual_paths - set(entries))
        untracked = sorted(set(entries) - actual_paths)
        raise AssertionError(
            f"Frozen manifest mismatch; missing entries={missing}, "
            f"missing files={untracked}"
        )
    for relative, expected in entries.items():
        path = ROOT / relative
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty frozen artifact: {relative}")
        if sha256(path) != expected:
            raise AssertionError(f"Frozen artifact checksum mismatch: {relative}")
    print(f"Frozen artifact validation: PASS ({len(entries)} files)")


if __name__ == "__main__":
    main()
