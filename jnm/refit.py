"""Run the JNM training and test protocols from verified raw recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUTF8="1")

import numpy as np
import pandas as pd

from fetch_recordings import MANIFEST, verify
from reaching import refit as refit_reaching


def run(script, *args, cwd):
    print("Running", script.name, *args, flush=True)
    subprocess.run([sys.executable, str(script), *map(str, args)], cwd=cwd, check=True)


def primary(c):
    return (c["dataset"] == "LINK" and c["model"] == "linear" and c["signal"] == "SpikingBandPower"
            and c["seed"] == 20260726 and c["context_mode"] in ("geometry_tensor", "causal_history"))


def check_fit(folder, output, job):
    name = job["id"]
    fit = json.loads((output / name / f"fits/{name}.json").read_text())
    original = json.loads((folder / f"fits/{name}.json").read_text())
    if fit["job"] != job or original["job"] != job:
        raise ValueError(f"Protocol mismatch in {name}")
    m, r = fit["metrics"], original["metrics"]
    linear = job["config"]["model"] == "linear"
    keys = ["context_r2", "context_mse", "train_trials", "test_trials", "innovation_alpha"]
    if linear:
        keys += ["exact_gain", "replacement_gain", "exact_r2", "exact_mse", "replacement_mse",
                 "exact_gain_ci_low", "exact_gain_ci_high", "final_context_alpha", "final_residualizer_alpha"]
        path = f"predictions/{name}.npz"
        with np.load(output / name / path) as new, np.load(folder / path) as old:
            for key in ("train_indices", "test_indices", "replacement_sources"):
                np.testing.assert_array_equal(new[key], old[key], err_msg=f"{name}: {key}")
            np.testing.assert_allclose(new["behavior"], old["behavior"], rtol=1e-12, atol=1e-12,
                                       err_msg=f"{name}: held-out targets")
            for key in ("context_prediction", "exact_prediction", "replacement_prediction"):
                np.testing.assert_allclose(new[key], old[key], rtol=1e-7, atol=1e-6, err_msg=f"{name}: {key}")
    else:
        keys += ["nonlinear_exact_r2", "nonlinear_gain", "nonlinear_replacement_gain", "nonlinear_mse"]
    for key in keys:
        np.testing.assert_allclose(m[key], r[key], rtol=1e-7, atol=1e-8, err_msg=f"{name}: {key}")
    gain = "exact_gain" if linear else "nonlinear_gain"
    return {"fit_id": name, **job["config"], "gain": m[gain], "archived_gain": r[gain],
            "abs_difference": abs(m[gain] - r[gain])}


def nested(folder, raw, dest, jobs, workers):
    dest.mkdir()
    def train(job):
        run(folder / "fit_model.py", job["id"], raw, dest / job["id"], cwd=dest)
        return check_fit(folder, dest, job)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(train, jobs))
    pd.DataFrame(rows).to_csv(dest / "comparison.csv", index=False)
    print(f"Verified {len(rows)} refits. Largest absolute gain difference:",
          max(row["abs_difference"] for row in rows), flush=True)


def simulation(source, out):
    run(source / "analysis/finger_and_benchmarks/fit_shared_geometry.py", cwd=out)
    rows = json.loads((out / "shared_geometry_output/results.json").read_text())["rows"]
    ref = pd.read_csv(source / "article/data/shared_geometry.csv").set_index(["seed", "context"])
    if len(rows) != len(ref) or {(r["seed"], r["context"]) for r in rows} != set(ref.index):
        raise ValueError("Unexpected seed or model in shared geometry simulation")
    for r in rows:
        key = (r["seed"], r["context"])
        for metric in ("context_r2", "exact_gain", "replacement_gain", "innovation_alpha"):
            np.testing.assert_allclose(r["metrics"][metric], ref.loc[key, metric], rtol=1e-7, atol=1e-8)
    print("Verified 20 shared geometry fits.", flush=True)


def benchmark_files(raw):
    def unique(prefix):
        return raw / next(p for p in MANIFEST if p.startswith(prefix))
    return ["--maze", unique("mc_maze_m/"), "--rtt", unique("mc_rtt/")]


def archived_benchmark(source, raw, out):
    scripts = source / "analysis/sensitivity"
    print("Checking Dataset 1 D05 with 2,000 bootstrap draws (Table S2).", flush=True)
    run(scripts / "benchmark_baselines.py", *benchmark_files(raw), "--bootstrap", 2000,
        "--output", out, cwd=out.parent)
    reference = scripts / "inputs/final_nlb_context_ladder/metrics.csv"
    index = ["dataset", "context_mode"]
    new = pd.read_csv(out / "metrics.csv").set_index(index).sort_index()
    old = pd.read_csv(reference).set_index(index).sort_index()
    pd.testing.assert_index_equal(new.index, old.index)
    for column in ("context_r2", "delta_innovation_r2", "delta_innovation_r2_context_matched",
                   "delta_innovation_r2_ci_low", "delta_innovation_r2_ci_high"):
        np.testing.assert_allclose(new[column], old[column], rtol=1e-7, atol=1e-8, err_msg=column)
    print("Verified the five archived exploratory gains and intervals.", flush=True)


def sensitivities(source, raw, out, workers):
    scripts = source / "analysis/sensitivity"
    out.mkdir()
    link = raw / "link"
    bench = benchmark_files(raw)
    archived_benchmark(source, raw, out / "final_nlb_context_ladder")
    for lead in (0, 40, 80, 120):
        run(scripts / "timing_and_baselines.py", "--data", link, "--bootstrap", 500,
            "--context-mode", "causal_history", "--sample-offset-ms", 320,
            "--neural-lead-ms", lead, "--output-lead-ms", lead,
            "--output", out / f"robust_link_causal_lead{lead}", cwd=out)
    for signal, code in (("SpikingBandPower", "sbp"), ("ThresholdCrossings", "tcr")):
        for mode in ("geometry_quadratic", "causal_history_quadratic"):
            run(scripts / "timing_and_baselines.py", "--data", link, "--signal", signal,
                "--context-mode", mode, "--output", out / f"robust_link_{mode}_{code}", cwd=out)
    models = out / "model_family"
    run(scripts / "model_family_link.py", "--data", link, "--workers", workers,
        "--output", models / "link", cwd=out)
    run(scripts / "model_family_benchmark.py", *bench, "--output", models / "nlb", cwd=out)
    for name, script in (("replacement_pool", "replacement_pool"), ("rff", "random_features")):
        args = [*bench, "--reference-output", models] if name == "rff" else []
        run(scripts / f"{script}.py", "--link-data", link, "--workers", workers, *args,
            "--output", out / "feature_and_matching" / name, cwd=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Prepared source directory from reproduce.py --audit")
    parser.add_argument("raw", type=Path, help="Directory populated by fetch_recordings.py")
    parser.add_argument("output", type=Path, help="New output directory")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--part", choices=["primary", "nested", "shared", "sensitivity", "d05", "reaching",
                                              "all", "LINK", "MC_Maze", "MC_RTT", "synthetic"])
    selection.add_argument("--fit", nargs="+", help="Specific identifiers in fits.json")
    parser.add_argument("--recording", nargs="+", help="Reaching basenames, for --part reaching")
    parser.add_argument("--context", nargs="+", help="Reaching model names, for --part reaching")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if (args.recording or args.context) and args.part != "reaching":
        parser.error("--recording and --context require --part reaching")
    source, raw, out = args.source.resolve(), args.raw.resolve(), args.output.resolve()
    if out.exists():
        parser.error("Choose a new output directory.")
    folder = source / "analysis/finger_and_benchmarks"
    jobs = json.loads((folder / "fits.json").read_text())
    part = args.part
    selected = [j for j in jobs if part in ("all", "nested") or (part == "primary" and primary(j["config"]))
                or j["config"]["dataset"] == part or j["id"] in (args.fit or [])]
    if args.fit and len(selected) != len(args.fit):
        parser.error("Unknown or duplicated fit identifier.")
    if selected and not (folder / "fits").is_dir():
        parser.error("Use the source directory prepared with --audit to verify refits.")
    requirements = set()
    for job in selected:
        c = job["config"]
        if c["dataset"] == "LINK":
            sub = "link_confirmation" if c["group"] == "confirmation" else "link"
            requirements.add(f"{sub}/{c['file']}")
        elif c["dataset"] in ("MC_Maze", "MC_RTT"):
            prefix = "mc_rtt/" if c["dataset"] == "MC_RTT" else "mc_maze_m/"
            requirements.update(p for p in MANIFEST if p.startswith(prefix))
    if part in ("all", "sensitivity"):
        requirements.update(p for p in MANIFEST if p.startswith(("link/", "mc_rtt/", "mc_maze_m/")))
    if part == "d05":
        requirements.update(p for p in MANIFEST if p.startswith(("mc_rtt/", "mc_maze_m/")))
    recordings = []
    if part in ("all", "reaching"):
        recordings = [p for p in MANIFEST if p.startswith("reaching/") and
                      (not args.recording or Path(p).name in args.recording)]
        if args.recording and len(recordings) != len(args.recording):
            parser.error("Unknown or duplicated reaching filename.")
        requirements.update(recordings)
    for path in sorted(requirements):
        verify(raw / path, MANIFEST[path])
    if part in ("all", "sensitivity"):
        files = {p.name for p in (raw / "link").glob("*obj*.nwb") if not p.name.startswith("._")}
        if files != {Path(p).name for p in MANIFEST if p.startswith("link/")}:
            parser.error("Use a directory containing exactly the 18 development recordings in link/.")
    out.mkdir(parents=True)
    if selected:
        nested(folder, raw, out / "nested", selected, args.workers)
    if part in ("all", "shared"):
        simulation(source, out)
    if part in ("all", "sensitivity"):
        sensitivities(source, raw, out / "sensitivity", args.workers)
    if part == "d05":
        archived_benchmark(source, raw, out / "d05_2000_draws")
    elif part == "all":
        # Retain both output paths without refitting the same models twice.
        from shutil import copytree
        copytree(out / "sensitivity/final_nlb_context_ladder", out / "d05_2000_draws")
    if recordings:
        refit_reaching(source, raw, out / "reaching", recordings, args.context or [])
    print("Completed:", out)


if __name__ == "__main__":
    main()
