"""Create a clean deterministic ZIP and its complete checksum inventory."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FROZEN_SUFFIXES = {".csv", ".json", ".npz", ".pdf"}
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    ".cache",
    ".pytest_cache",
    "__pycache__",
    "reproduced",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def included_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if (
            path.name.startswith("._")
            or path.suffix == ".pyc"
            or any(part in EXCLUDED_PARTS for part in relative.parts)
        ):
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.relative_to(ROOT).as_posix())


def write_checksums() -> None:
    checksum_path = ROOT / "CHECKSUMS.sha256"
    entries = [path for path in included_files() if path != checksum_path]
    checksum_path.write_text(
        "".join(
            f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n"
            for path in entries
        ),
        encoding="utf-8",
    )


def write_frozen_checksums() -> None:
    entries = []
    for directory_name in ("outputs", "submission_source"):
        for path in sorted((ROOT / directory_name).rglob("*")):
            if (
                path.is_file()
                and path.suffix.lower() in FROZEN_SUFFIXES
                and not path.name.startswith("._")
            ):
                entries.append(path)
    (ROOT / "FROZEN_ARTIFACTS.sha256").write_text(
        "".join(
            f"{sha256(path)}  {path.relative_to(ROOT).as_posix()}\n"
            for path in entries
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checksums-only", action="store_true")
    args = parser.parse_args()
    write_frozen_checksums()
    write_checksums()
    if args.checksums_only:
        print(ROOT / "CHECKSUMS.sha256")
        return
    output = args.output.expanduser().resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Final ZIP must be written outside the package tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in included_files():
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)
    print(output)


if __name__ == "__main__":
    main()
