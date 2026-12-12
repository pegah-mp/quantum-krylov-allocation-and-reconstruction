"""Run the three numerical experiments from the real-time quantum Krylov manuscript."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform


EXPERIMENTS = ("allocation", "reconstruction", "comparison")


def run_jobs(function, jobs, workers):
    if workers == 1:
        for job in jobs:
            print(f"  {function(*job)}", flush=True)
        return
    from concurrent.futures import as_completed

    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        for future in as_completed(futures):
            print(f"  {future.result()}", flush=True)


def simulate(name, folder, smoke, workers):
    import matplotlib
    import mpmath
    import numpy as np
    import pandas as pd
    import scipy
    from krylov import allocation, comparison, reconstruction, protocol

    folder.mkdir(parents=True, exist_ok=False)
    if name == "allocation":
        seed = protocol.ALLOCATION_SEED
        jobs = [(folder, n, protocol.SMOKE_REPS if smoke else protocol.allocation_repetitions(n))
                for n in protocol.ALLOCATION_BUDGETS]
        run_jobs(allocation.simulate_budget, jobs, workers)
        allocation.combine_budgets(folder)
        cells = [{"budget": n, "repetitions": reps} for _, n, reps in jobs]
    elif name == "reconstruction":
        seed = protocol.RECONSTRUCTION_SEED
        reps = protocol.SMOKE_REPS if smoke else protocol.RECONSTRUCTION_REPS
        jobs = [(folder, reps, n) for n in protocol.RECONSTRUCTION_BUDGETS]
        run_jobs(reconstruction.simulate_budget, jobs, workers)
        cells = [{"budget": n, "repetitions": reps} for _, reps, n in jobs]
    else:
        seed = protocol.COMPARISON_SEED
        reps = protocol.SMOKE_REPS if smoke else protocol.COMPARISON_REPS
        jobs = [(i, n, reps, folder) for i in range(len(comparison.CASES))
                for n in protocol.COMPARISON_BUDGETS]
        run_jobs(comparison.simulate_cell, jobs, workers)
        cells = [{"case": comparison.CASES[i], "budget": n, "repetitions": reps}
                 for i, n, reps, _ in jobs]

    metadata = {
        "experiment": name, "profile": "smoke" if smoke else "paper",
        "master_seed": seed, "cells": cells,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__,
                     "matplotlib": matplotlib.__version__, "mpmath": mpmath.__version__},
    }
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def check_reconstruction(folder, budget, repetitions):
    from krylov.reconstruction_checks import audit_projection, verify_budget

    cell = folder / str(budget)
    audit_projection(cell)
    verify_budget(cell, budget, repetitions)
    return str(budget)


def verify(name, folder, smoke, workers):
    from krylov import protocol
    from krylov.record_checks import verify_allocation, verify_comparison_cell

    if name == "allocation":
        verify_allocation(folder, smoke)
    elif name == "reconstruction":
        reps = protocol.SMOKE_REPS if smoke else protocol.RECONSTRUCTION_REPS
        jobs = [(folder, n, reps) for n in protocol.RECONSTRUCTION_BUDGETS]
        run_jobs(check_reconstruction, jobs, workers)
    else:
        reps = protocol.SMOKE_REPS if smoke else protocol.COMPARISON_REPS
        jobs = [(folder, i, n, reps) for i in range(len(protocol.COMPARISON_CASES))
                for n in protocol.COMPARISON_BUDGETS]
        run_jobs(verify_comparison_cell, jobs, workers)


def analyze(name, root, smoke, bootstrap):
    import matplotlib
    matplotlib.use("Agg")
    from krylov import allocation_figures, reconstruction_figure, comparison_figure

    analyses = {"allocation": allocation_figures.analyze,
                "reconstruction": reconstruction_figure.analyze,
                "comparison": comparison_figure.analyze}
    figures = root / "figures"
    summaries = root / "summaries"
    figures.mkdir(exist_ok=True)
    summaries.mkdir(exist_ok=True)
    with matplotlib.rc_context():
        analyses[name](root / name, figures, summaries, smoke)
    if bootstrap and name == "comparison":
        from krylov import protocol
        from krylov.comparison_intervals import paired_contrasts

        reps = protocol.SMOKE_REPS if smoke else protocol.COMPARISON_REPS
        paired_contrasts(root / name, summaries / "paired_bootstrap", reps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("all", *EXPERIMENTS), default="all",
                        help="experiment to run (default: all three)")
    parser.add_argument("--stage", choices=("all", "simulate", "verify", "analyze"), default="all",
                        help="default: simulate, verify records, and produce the figures")
    parser.add_argument("--smoke", action="store_true",
                        help="use five trials per cell with the paper's shots, seeds and solvers")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="number of independent budget or case workers (default: up to 4)")
    parser.add_argument("--output", type=Path, help="run directory (default: runs/paper or runs/smoke)")
    parser.add_argument("--bootstrap", action="store_true",
                        help="also calculate seven-case paired bootstrap intervals during analysis")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.bootstrap and (args.stage not in ("all", "analyze")
                           or args.experiment not in ("all", "comparison")):
        parser.error("--bootstrap requires analysis of the seven-case comparison")
    if not __debug__ and args.stage in ("all", "verify"):
        parser.error("Verification requires Python assertions. Run without -O.")

    # Set before importing NumPy or SciPy and before starting worker processes.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"

    root = (args.output or Path("runs") / ("smoke" if args.smoke else "paper")).resolve()
    names = EXPERIMENTS if args.experiment == "all" else (args.experiment,)
    stages = ("simulate", "verify", "analyze") if args.stage == "all" else (args.stage,)
    for name in names:
        folder = root / name
        if "simulate" in stages and folder.exists():
            parser.error(f"Simulation output already exists: {folder}. Choose a fresh --output.")
        if "simulate" not in stages and not folder.is_dir():
            parser.error(f"Missing trial directory: {folder}")
    for name in names:
        for stage in stages:
            print(f"{stage.capitalize()} {name}", flush=True)
            if stage == "simulate":
                simulate(name, root / name, args.smoke, args.workers)
            elif stage == "verify":
                verify(name, root / name, args.smoke, args.workers)
            else:
                analyze(name, root, args.smoke, args.bootstrap)
    print(f"Completed. Outputs: {root}", flush=True)


if __name__ == "__main__":
    main()
