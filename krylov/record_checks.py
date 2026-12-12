"""Check shot accounting, reporting bounds and saved moments before analyzing a run."""

import csv
import json

import numpy as np
import pandas as pd

from . import allocation, comparison
from .protocol import SMOKE_REPS, allocation_repetitions


def verify_allocation(folder, smoke):
    allocation.verify_model()
    model = json.loads((folder / "model_validation.json").read_text())
    benchmark = allocation.setup()[-1]
    for key in ("Estar", "Vstar", "Vuniform", "Smin", "ritz_gap"):
        np.testing.assert_allclose(model[key], benchmark[key], rtol=1e-8, atol=1e-10)

    seen = {budget: set() for budget in allocation.BUDGETS}
    pilot_sizes = {n: int(allocation.pilot_counts(n).sum()) for n in allocation.BUDGETS}
    with (folder / "trial_results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            budget, index = int(row["N"]), int(row["trial"])
            if budget not in seen or index in seen[budget]:
                raise ValueError(f"Unexpected or repeated allocation record at {budget}, {index}")
            seen[budget].add(index)
            if int(row["Np"]) != pilot_sizes[budget] or int(row["n"]) != budget - int(row["Np"]):
                raise ValueError(f"Incorrect pilot cost at {budget}, trial {index}")
            for method in ("learned", "uniform"):
                counts = np.asarray(json.loads(row[f"counts_{method}"]))
                if (counts.shape != (allocation.Q,) or counts.dtype.kind not in "iu"
                        or counts.min() <= 0 or counts.sum() != int(row["n"])):
                    raise ValueError(f"Invalid {method} allocation at {budget}, trial {index}")
                energy = float(row[f"energy_{method}"])
                if not -1 <= energy <= 1:
                    raise ValueError(f"Invalid {method} energy at {budget}, trial {index}")
                np.testing.assert_allclose(
                    float(row[f"error2_{method}"]), (energy - model["Estar"])**2,
                    rtol=1e-12, atol=1e-16,
                )
    for budget, indices in seen.items():
        expected = SMOKE_REPS if smoke else allocation_repetitions(budget)
        if indices != set(range(expected)):
            raise ValueError(f"Missing allocation trials at {budget}")


def verify_comparison_cell(folder, case_id, budget, repetitions):
    """Recompute the five energy reports and verify total costs from the saved counts."""
    case, m = comparison.CASES[case_id]
    stem = f"{case}_m{m}_N{budget}"
    frame = pd.read_csv(folder / f"{stem}.csv")
    pairs = (("u_raw", "y_u"), ("a_raw", "y_a"), ("u_sp", "fit_u"),
             ("a_sp", "fit_a"), ("full_uniform_direct", "y_full"))
    if (len(frame) != repetitions or not np.array_equal(frame.rep, np.arange(repetitions))
            or not frame.case.eq(case).all() or not frame.m.eq(m).all() or not frame.N.eq(budget).all()):
        raise ValueError(f"Incorrect trial records for {stem}")
    with np.load(folder / f"{stem}.npz", allow_pickle=False) as saved:
        pilot, uniform, learned = (saved[key] for key in ("counts_p", "counts_u", "counts_a"))
        if (not np.all(pilot > 0) or not np.all(uniform > 0) or not np.all(learned > 0)
                or not frame.Np.eq(int(pilot.sum())).all()
                or not frame.n.eq(int(uniform.sum())).all()
                or int(pilot.sum() + uniform.sum()) != budget
                or not np.all(pilot.sum() + learned.sum(axis=1) == budget)
                or learned.shape != (repetitions, len(uniform))):
            raise ValueError(f"Incorrect pilot or production counts for {stem}")
        np.testing.assert_allclose(frame.target, saved["target"], atol=1e-14, rtol=0)
        for field, array in pairs:
            moments = saved[array]
            if moments.shape != (repetitions, 4*m - 3):
                raise ValueError(f"Incorrect moment-vector shape for {stem}, {array}")
            energies = [comparison.energy(z, m)[0] for z in moments]
            np.testing.assert_allclose(energies, frame[field], atol=1e-12, rtol=0)
    return stem
