"""Reproduce the submitted figures and tables. Use --audit to check archived fits."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pandas as pd
from tables import build
from verify_sources import check_inputs, check_nested

HERE = Path(__file__).resolve().parent
CODE = HERE / "Supplementary_code.zip"
CODE_SHA256 = "71d297cb1d771247cf6847f98fc1d25db9c432eb15cab956112e66bdde55a70c"
# Headers and cells checked against Tables S1–S6. UTF-8 CSV, LF line endings.
CHECKS = [
    "2a01955657cc916a3703f82f0d572a083a474680c20379299f42350a220ce4e8",
    "a39d7cc0e7c47444fbf76564783e48eed7455e70fcbee01d043389ce1845b360",
    "dd5508b5e1a50ffd707603e3e2174bc3d1a1e2af0937a38916b3c87a6a8a8db4",
    "bf0b0bfab0fb020c44533acd8402624f39e4d0f6f392e4e4a6a0b186186a876a",
    "ace1517a3576768177159344bbed843167e171b2eb4e4f08ec4ed0d482f95e75",
    "da59974a00a1044684f1b3429e618b31ac976edd1b85ff1e5e31486c8777a335",
]


def check(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected contents of {path}")


def run(folder, script, *args, log=None):
    print("Running", Path(script).name, flush=True)
    command = [sys.executable, str(script), *map(str, args)]
    if log is None:
        subprocess.run(command, cwd=folder, check=True)
    else:
        with log.open("xb") as stream:
            subprocess.run(command, cwd=folder, stdout=stream, check=True)


def audit(source, out):
    run(source, "analysis/finger_and_benchmarks/replay_predictions.py", log=out / "prediction_audit.txt")
    print((out / "prediction_audit.txt").read_text().strip())
    check_nested(source)
    tables = out / "sensitivity"
    run(source, "analysis/sensitivity/build_tables.py", "--analysis-root",
        source / "analysis/sensitivity/inputs", "--output", tables)
    refs = sorted((source / "analysis/sensitivity/reference_tables").glob("*.csv"))
    if len(refs) != 9:
        raise ValueError("Incomplete sensitivity reference tables")
    for ref in refs:
        pd.testing.assert_frame_equal(pd.read_csv(ref), pd.read_csv(tables / ref.name),
                                      check_exact=False, rtol=1e-10, atol=1e-10)
    print("Verified all nine sensitivity tables.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New output directory")
    parser.add_argument("--audit", action="store_true", help="Restore and replay the November release")
    parser.add_argument("--archive", type=Path, help="Use a local copy of the November release (implies --audit)")
    args = parser.parse_args()
    out = args.destination.resolve()
    if out.exists():
        parser.error("Choose a new output directory.")
    check(CODE, CODE_SHA256)
    out.mkdir(parents=True)
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(out / ".matplotlib"), PYTHONUTF8="1")
    source, submission = out / "source", out / "submission"
    flags = ["--source-only"]
    if args.archive:
        flags = ["--archive", args.archive.resolve()]
    elif args.audit:
        flags = []
    run(HERE.parent, "prepare_finger_velocity.py", source, *flags)
    with ZipFile(CODE) as z:
        z.extractall(submission)
    check_inputs(source, submission)
    run(submission, "verify_link.py", log=out / "link_summary.txt")
    run(submission, "compare_estimators.py")
    counts = out / "s6_counts.csv"
    run(submission, "table_s6.py", log=counts)
    build(source, counts, out / "tables")
    for i, digest in enumerate(CHECKS, 1):
        check(out / f"tables/Table_S{i}.csv", digest)
    print("Verified all six submission tables.")
    run(submission, "make_figures.py")
    run(submission, "make_supplementary_figures.py")
    for prefix in ("Fig", "FigS"):
        for i in range(1, 5):
            for ext, header in [("pdf", b"%PDF-"), ("png", b"\x89PNG\r\n\x1a\n")]:
                image = submission / f"{prefix}{i}.{ext}"
                with image.open("rb") as f:
                    if f.read(len(header)) != header:
                        raise ValueError(f"Invalid output: {image}")
    if args.audit or args.archive:
        audit(source, out)
    print("Figures 1–4, S1–S4:", submission)
    print("Tables S1–S6:", out / "tables")


if __name__ == "__main__":
    main()
