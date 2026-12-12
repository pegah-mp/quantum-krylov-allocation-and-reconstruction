"""Independent geometry, continuous-projection and seeded-replay checks for the four-spin experiment."""

import json

import mpmath as mp
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.linalg import eigh

from .projection import atoms
from .models import matrices, eval_energy
from .reconstruction import L, U, tau, m, SEED, setup, fit, report_energy


def audit_projection(folder):
    """Check the moment normals and bound the fit gap over the entire energy interval."""
    ex, _, Om, _, rays, pred = setup()
    # Independent angular integration of Euclidean projection onto the wedge.
    th = pred['theta']
    t1 = np.array([np.cos(th / 2), np.sin(th / 2)])
    t2 = t1 * np.array([1, -1])

    def projected(phi):
        v = np.array([np.cos(phi), np.sin(phi)])
        if v[0] >= 0 and abs(v[1]) <= v[0] * np.tan(th / 2):
            return v
        candidates = [np.zeros(2), max(0, v @ t1) * t1, max(0, v @ t2) * t2]
        return min(candidates, key=lambda z: np.linalg.norm(v - z))
    k = [quad(
        lambda x: projected(x)[j] ** 2 / np.pi,
        -np.pi,
        np.pi,
        epsabs=1e-11,
        points=[-th / 2, th / 2, -th / 2 - np.pi / 2, th / 2 + np.pi / 2],
    )[0] for j in range(2)]
    # 80-digit Hermite interpolation independently checks normal directions.
    mp.mp.dps = 80

    def av(x):
        return mp.matrix([
            1,
            x,
            mp.cos(mp.mpf('2.5') * x),
            x * mp.cos(mp.mpf('2.5') * x),
            -mp.sin(mp.mpf('2.5') * x),
            -x * mp.sin(mp.mpf('2.5') * x),
        ])

    def dv(x):
        return mp.matrix([mp.diff(lambda t: av(t)[j], x) for j in range(6)])
    energies = [mp.mpf(float(v)) for v in ex.mod['evals'][ex.mod['p'] > 0]]
    errs = []
    for col, endpoint in enumerate([L, U]):
        rows = [list(av(e)) for e in energies] + [list(dv(e)) for e in energies]
        rows.append(list(av(mp.mpf(endpoint))))
        M = mp.matrix(rows)
        sol = mp.lu_solve(M[:, :5], -M[:, 5])
        a = mp.matrix(list(sol) + [mp.mpf(1)])
        aa = np.array(list(a), float)[1:]
        aa /= np.linalg.norm(aa)
        b = rays[:, col] / np.linalg.norm(rays[:, col])
        errs.append(float(min(np.linalg.norm(aa - b), np.linalg.norm(aa + b))))
    result = {
        'integrated_k': k,
        'formula_k': [pred['k_plus'], pred['k_minus']],
        'max_k_discrepancy': float(max(abs(np.array(k) - [pred['k_plus'], pred['k_minus']]))),
        'normal_direction_errors_vs_80_digit': errs,
    }
    # Full continuous-domain lower bound from interpolation and a global derivative bound.
    # For f in C2 on each grid cell, min f >= min nodal f - h^2 sup|f''|/8.
    grid = np.linspace(L, U, 65537)
    D = atoms(grid, m, tau)
    h = grid[1] - grid[0]
    limits = np.array([
        0,
        tau * tau,
        2 * tau + max(abs(L), abs(U)) * tau * tau,
        tau * tau,
        2 * tau + max(abs(L), abs(U)) * tau * tau,
    ])
    rows = []
    for path in sorted(folder.glob('moments_*.npz')):
        n = int(path.stem.split('_')[1])
        with np.load(path, allow_pickle=False) as data:
            y, z = (data['y'], data['z'])
        C = Om / n
        coef = np.linalg.solve(C, (z - y).T).T
        vals = []
        for start in range(0, len(y), 100):
            cc = coef[start:start + 100]
            zz = z[start:start + 100]
            min_grid = (cc @ D).min(1)
            M2 = np.abs(cc) @ limits
            # Conservative floating-point allowance (not interval arithmetic).
            rounding = 1e-12 * (1 + np.abs(cc) @ np.ones(5))
            gap = np.maximum(0, np.sum(cc * zz, axis=1) - min_grid + M2 * h * h / 8 + rounding)
            vals.extend(gap)
        gap = np.array(vals)
        radius = np.sqrt(2 * gap * np.linalg.eigvalsh(C)[-1])
        ss = np.array([np.linalg.eigvalsh(matrices(v, m)[1])[0] for v in z])
        a = pd.read_csv(folder / f'trials_{n}.csv')
        margin = ss - np.sqrt(2) * radius
        if not np.all(margin > 1e-8):
            raise ValueError("The overlap margin cannot certify the numerical energy error.")
        err = np.sqrt(2) * (1 + np.abs(a.spectral)) * radius / margin
        risk_bound = n * np.mean(2 * np.abs(a.spectral - a.target) * err + err**2)
        row = dict(
            n=n,
            max_continuous_gap_bound=float(max(gap)),
            mean_gap_bound=float(np.mean(gap)),
            scaled_MSE_numerical_error_bound=float(risk_bound),
            positive_overlap_margin=True,
        )
        rows.append(row)
        pd.DataFrame({'gap_bound': gap, 'energy_error_bound': err}).to_csv(
            folder / f'audit_{n}.csv',
            index=False,
        )
    if not rows:
        raise ValueError(f'No saved moment records in {folder}')
    np.testing.assert_allclose(k, [pred['k_plus'], pred['k_minus']], rtol=0, atol=1e-10)
    if max(errs) > 1e-09:
        raise ValueError('Wedge normals disagree with the high-precision check')
    result['continuous_projection_audit'] = rows
    (folder / 'audit.json').write_text(json.dumps(result, indent=2))
    return result


def verify_budget(folder, nominal_budget, expected_reps):
    """Recompute every reported energy and replay the first three trials from the budget seed."""
    ex, R, Om, g, rays, pred = setup()
    geometry = json.loads((folder / "geometry.json").read_text())
    if (geometry["seed"] != SEED or geometry["requested_budgets"] != [nominal_budget]
            or geometry["repetitions"] != expected_reps or geometry["settings"] != ex.Q):
        raise ValueError(f"Unexpected protocol metadata for budget {nominal_budget}")
    for key, value in pred.items():
        np.testing.assert_allclose(geometry["prediction"][key], value, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose([pred["raw"], pred["gain"]], [5.382033578, 2.472212230],
                               atol=1e-8, rtol=0)
    errs = []
    for s in ex.settings:
        V = np.array([[-1.0], [1.0]]) if s.kind == 'diag' else np.array([
            [-1, -1, 1],
            [-1, 1, -1],
            [1, -1, -1],
            [1, 1, 1],
        ])
        mu = s.p @ V
        G = (V - mu).T @ np.diag(s.p) @ (V - mu)
        errs.extend([np.max(abs(mu - s.mean)), np.max(abs(G - s.Gamma))])
    steps = [1e-05, 1e-06, 1e-07]
    gradient = []
    for h in steps:
        fd = np.array([
            (eval_energy(ex.zstar + h*v, m) - eval_energy(ex.zstar - h*v, m)) / (2*h)
            for v in np.eye(len(g))
        ])
        gradient.append(float(max(abs(fd - g))))
    replay = []
    n = nominal_budget // ex.Q * ex.Q
    path = folder / f'moments_{n}.npz'
    with np.load(path, allow_pickle=False) as data:
        saved = {k: data[k] for k in ('y', 'z')}
    trials = pd.read_csv(folder / f'trials_{n}.csv')
    ex.rng = np.random.default_rng(np.random.SeedSequence([SEED, nominal_budget]))
    if (len(trials) != expected_reps or saved['y'].shape != saved['z'].shape
            or saved['y'].shape != (expected_reps, 5)):
        raise ValueError(f'Incorrect number of records at {nominal_budget}')
    for key, energy in [('y', 'raw'), ('z', 'spectral')]:
        if not np.isfinite(saved[key]).all():
            raise ValueError(f'Nonfinite {key} at {nominal_budget}')
        np.testing.assert_allclose(
            [report_energy(q) for q in saved[key]],
            trials[energy],
            rtol=0,
            atol=1e-13,
        )
    for j in range(min(3, expected_reps)):
        y = sum((r @ ex.sample(s, n // ex.Q) for r, s in zip(R, ex.settings)))
        z, meta = fit(y, Om / n)
        assert abs(report_energy(y) - trials.raw.iloc[j]) < 1e-12
        assert abs(report_energy(z) - trials.spectral.iloc[j]) < 1e-12
        replay.append(
            dict(
                n=n,
                rep=j,
                raw_max_error=float(max(abs(y - saved['y'][j]))),
                fit_max_error=float(max(abs(z - saved['z'][j]))),
            ),
        )
    V = ex.mod['evecs']
    ev = ex.mod['evals']
    H = ex.mod['H']
    orth = np.linalg.norm(V.conj().T @ V - np.eye(len(V)), 2)
    res = np.linalg.norm(H - V * ev @ V.conj().T, 2)
    hm, sm = matrices(ex.zstar, m)
    margins = {k: float(eigh(v, eigvals_only=True)[0]) for k, v in [
        ('S', sm),
        ('H-LS', hm - L * sm),
        ('US-H', U * sm - hm),
    ]}
    assert min(margins.values()) > 0
    result = dict(
        categorical_moment_max_error=float(max(errs)),
        GLS_unbiased_error=float(
            np.linalg.norm(sum((r @ s.mean for r, s in zip(R, ex.settings))) - ex.zstar),
        ),
        gradient_step_sizes=steps,
        gradient_max_errors=gradient,
        full_spectrum_extrema=ev[[0, -1]].tolist(),
        eigendecomposition_residual=float(res),
        orthogonality_error=float(orth),
        ideal_matrix_margins=margins,
        replay=replay,
    )
    assert max(errs) < 1e-12 and max(gradient) < 1e-06
    assert all((r['raw_max_error'] < 1e-12 and r['fit_max_error'] < 1e-09 for r in replay))
    (folder / 'controlled_verification.json').write_text(json.dumps(result, indent=2))
    return result
