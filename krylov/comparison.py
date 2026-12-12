"""Equal-budget comparison of direct pooling and GLS with allocation and reconstruction."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from .models import Experiment, model, matrices, eig_gradient, covar, gls_maps
from .projection import atoms, project
from .protocol import (
    COMPARISON_BUDGETS as BUDGETS,
    COMPARISON_CASES as CASES,
    COMPARISON_SEED as BASE_SEED,
)


def balanced(total, Q):
    n = np.full(Q, total // Q, dtype=int)
    n[:total - n.sum()] += 1
    return n


def covariance(maps, ns, covs):
    d = maps[0].shape[0]
    C = sum((R @ G @ R.T / n for R, n, G in zip(maps, ns, covs)), np.zeros((d, d)))
    return (C + C.T) / 2


def linear(maps, obs):
    return sum((R @ o for R, o in zip(maps, obs)), np.zeros(maps[0].shape[0]))


def energy(z, m):
    H, S = matrices(z, m)
    s = float(eigh(S, eigvals_only=True)[0])
    out = dict(minS=s, negative=int(s < 0), failed=0, clipped=0)
    if s < 1e-08:
        return (0.0, dict(out, failed=1))
    try:
        e = float(eigh(H, S, eigvals_only=True, check_finite=False)[0])
        return (float(np.clip(e, -1, 1)), dict(out, clipped=int(e < -1 or e > 1)))
    except (ValueError, np.linalg.LinAlgError):
        return (0.0, dict(out, failed=1))


def checked_project(D, y, C, tol=2e-07, production_budget=None):
    # The solver returns a feasible convex combination of grid atoms.
    # Retain every output and achieved gap. A numerical exception uses raw energy
    # as a declared fallback, rather than dropping that trial.
    try:
        floor = 1e-12 if production_budget is None else min(1e-12, float(production_budget) ** (-2))
        z, meta = project(D, y, C, tol=tol, max_iter=2400, cov_floor=floor)
        return (z, dict(meta, exception=0))
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as e:
        return (y.copy(), dict(
            gap=np.nan,
            iterations=0,
            active=0,
            objective=np.nan,
            exception=1,
            message=str(e),
        ))


def simulate_cell(case_id, N, reps, outdir):
    """Run all five estimators using shared pilots and paired raw/reconstructed estimates."""
    G = 3201
    name, m = CASES[case_id]
    outdir = Path(outdir)
    stem = f'{name}_m{m}_N{N}'
    start = time.time()
    ex = Experiment(model(name), m)
    D = atoms(np.linspace(-1, 1, G), m, ex.mod['tau'])
    Np = round(0.2 * N)
    n = N - Np
    nu = balanced(n, ex.Q)
    record_names = ("y_u", "y_a", "fit_u", "fit_a", "C_u", "C_a", "counts_a", "y_full")
    arrays = {key: [] for key in record_names}
    rows = []
    for rep in range(reps):
        ex.rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, case_id, N, rep, 0]))
        pn, po, pg = ex.pilot(Np)
        zp, _ = ex.gls(pn, po, pg)
        g = eig_gradient(zp, m)
        na, _ = ex.allocate(n, pg, g, iterations=22, explore=0.16)
        # Unbiased empirical covariance plus a pilot-only vanishing ridge.
        pc = [
            covar(mean, setting.kind) * count / (count - 1) + np.eye(len(mean)) / count
            for setting, mean, count in zip(ex.settings, po, pn)
        ]
        ex.rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, case_id, N, rep, 1]))
        ou = [ex.sample(s, int(nn)) for s, nn in zip(ex.settings, nu)]
        if np.array_equal(na, nu):
            oa = ou
        else:
            ex.rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, case_id, N, rep, 2]))
            oa = [ex.sample(s, int(nn)) for s, nn in zip(ex.settings, na)]
        row = dict(
            case=name,
            m=m,
            N=N,
            Np=Np,
            n=n,
            rep=rep,
            target=ex.trueE,
            ideal_minS=ex.minS,
            pilot_stable=int(g is not None),
            allocations_equal=int(np.array_equal(na, nu)),
            counts_min=int(na.min()),
        )
        assert pn.sum() + nu.sum() == N and pn.sum() + na.sum() == N
        for arm, ns, obs in [('u', nu, ou), ('a', na, oa)]:
            maps = gls_maps(ex, ns, pg)
            y = linear(maps, obs)
            C = covariance(maps, ns, pc)
            if rep == 0:
                ref, _ = ex.gls(ns, obs, pg)
                assert np.max(abs(y - ref)) < 1e-09
                assert np.max(abs(linear(maps, [s.mean for s in ex.settings]) - ex.zstar)) < 1e-09
            fit, meta = checked_project(D, y, C, production_budget=n)
            for stage, z in [('raw', y), ('sp', fit)]:
                e, diagnostic = energy(z, m)
                key = f'{arm}_{stage}'
                row[key] = e
                row.update({f'{key}_{k}': v for k, v in diagnostic.items()})
            row[f'{arm}_gap'] = meta['gap']
            row[f'{arm}_solver_exception'] = meta['exception']
            row[f'{arm}_iterations'] = meta['iterations']
            row[f'{arm}_cov_floor_active'] = int(
                eigh(C, eigvals_only=True)[0] < min(1e-12, float(n) ** (-2)),
            )
            arrays['y_' + arm].append(y)
            arrays['fit_' + arm].append(fit)
            arrays['C_' + arm].append(C)
        # The all-shot baseline directly pools both uniform batches. Its deterministic
        # counts differ by at most two shots between settings after rounding.
        nt = pn + nu
        ot = [(np_ * a + nf * b) / nn for np_, nf, nn, a, b in zip(pn, nu, nt, po, ou)]
        yf = ex.direct(nt, ot)
        ef, diagf = energy(yf, m)
        row['full_uniform_direct'] = ef
        row.update({f'full_uniform_direct_{k}': v for k, v in diagf.items()})
        arrays['y_full'].append(yf)
        arrays['counts_a'].append(na)
        rows.append(row)
        if (rep + 1) % 100 == 0:
            print(stem, rep + 1, 'elapsed', round(time.time() - start, 1), flush=True)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(outdir / (stem + '.csv'), index=False)
    np.savez_compressed(
        outdir / (stem + '.npz'),
        **{k: np.asarray(v) for k, v in arrays.items()},
        zstar=ex.zstar,
        counts_u=nu,
        counts_p=pn,
        grid=np.linspace(-1, 1, G),
        target=ex.trueE,
        tau=ex.mod['tau'],
    )
    return stem
