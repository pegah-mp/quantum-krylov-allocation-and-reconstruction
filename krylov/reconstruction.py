"""Four-spin reconstruction on a continuous energy interval, with the two-normal prediction."""

import json
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from scipy.optimize import least_squares, brentq

from .models import Experiment, model, matrices, eval_energy, eig_gradient, gls_maps
from .projection import atoms
from .protocol import RECONSTRUCTION_BUDGETS as BUDGETS, RECONSTRUCTION_SEED as SEED

L, U, tau, m = (-0.7, 0.4, 2.5, 2)


def setup():
    """Construct the two-energy state, exact GLS map, covariance and wedge prediction."""
    specification = model('xxz4_sparse')
    specification['tau'] = tau
    probabilities = np.zeros(len(specification['evals']))
    probabilities[[0, 13]] = [0.6, 0.4]
    specification['p'] = probabilities
    coefficients = np.sqrt(probabilities) * np.exp(0.31j * np.arange(len(probabilities)))
    specification['psi'] = specification['evecs'] @ coefficients
    ex = Experiment(specification, m, seed=2026103001)
    R = gls_maps(ex, np.ones(ex.Q), [s.Gamma + 1e-08 * np.eye(len(s.mean)) for s in ex.settings])
    Om = ex.Q * sum((r @ s.Gamma @ r.T for r, s in zip(R, ex.settings)))
    g = eig_gradient(ex.zstar, m)
    E = ex.mod['evals'][ex.mod['p'] > 0]
    H = np.vstack([atoms(E, m, tau, 0, True).T, atoms(E, m, tau, 1, True).T])
    rays = []
    for endpoint in [L, U]:
        a = null_space(np.vstack([H, atoms([endpoint], m, tau, 0, True).T]))[:, 0]
        if a @ atoms([0], m, tau, 0, True)[:, 0] < 0:
            a = -a
        rays.append(a[1:])
    rays = np.column_stack(rays)
    pred = wedge_prediction(Om, g, rays)
    return (ex, R, Om, g, rays, pred)


def wedge_prediction(C, g, rays):
    ev, U = eigh(C)
    root = U * np.sqrt(ev) @ U.T
    ns = root @ rays
    ns /= np.linalg.norm(ns, axis=0)
    theta = np.pi - np.arccos(np.clip(ns[:, 0] @ ns[:, 1], -1, 1))
    # Inward rays; wedge bisector is their sum. Other axis is orthogonal.
    e1 = ns.sum(1)
    e1 /= np.linalg.norm(e1)
    e2 = ns[:, 1] - ns[:, 0]
    e2 /= np.linalg.norm(e2)
    h = root @ g
    a = e1 @ h
    b = e2 @ h
    kp = (theta + np.sin(theta)) / (2 * np.pi) + (1 + np.cos(theta)) / 4
    km = (theta - np.sin(theta)) / (2 * np.pi) + (1 - np.cos(theta)) / 4
    gain = (1 - kp) * a * a + (1 - km) * b * b
    return dict(
        theta=float(theta),
        k_plus=float(kp),
        k_minus=float(km),
        raw=float(g @ C @ g),
        gain=float(gain),
        fraction=float(gain / (g @ C @ g)),
        gamma2=float(a * a + b * b),
    )


def report_energy(z):
    """Report the energy after applying the overlap safeguard and interval bounds."""
    return float(np.clip(eval_energy(z, m), L, U))


def fit(y, C, tol=1e-06):
    """Initialize on 401 energies and optimize both weights and continuous energy locations."""
    ev, V = eigh(C)
    B = V / np.sqrt(ev) @ V.T
    # Public coarse grid only initializes the continuous solver.
    grid = np.linspace(L, U, 401)
    D = atoms(grid, m, tau)
    A = B @ (D - y[:, None])
    # Fully corrective grid projection, retaining weights and nodes.
    ids = [np.argmin(np.sum(A * A, axis=0))]
    w = np.ones(1)
    for it in range(800):
        p = A[:, ids] @ w
        dots = A.T @ p
        j = int(np.argmin(dots))
        gap = p @ p - dots[j]
        if gap < 1e-07 or j in ids:
            break
        ids.append(j)
        w = np.r_[w, 0.0]
        for _ in range(100):
            X = A[:, ids]
            t = np.linalg.lstsq(X[:, 1:] - X[:, [0]], -X[:, 0], rcond=1e-13)[0]
            wa = np.r_[1 - t.sum(), t]
            if min(wa) >= -1e-12:
                w = np.maximum(wa, 0)
                w /= w.sum()
                break
            neg = wa < -1e-12
            frac = np.min(w[neg] / (w[neg] - wa[neg]))
            w += frac * (wa - w)
            keep = w > 1e-13
            ids = list(np.array(ids)[keep])
            w = w[keep]
            w /= w.sum()
    x = grid[ids]
    for outer in range(12):
        k = len(w)

        def fun(v):
            ww, xx = (v[:k], v[k:])
            ww = ww / ww.sum()
            return B @ (atoms(xx, m, tau) @ ww - y)

        def jac(v):
            ww, xx = (v[:k], v[k:])
            tot = ww.sum()
            ww = ww / tot
            D = atoms(xx, m, tau)
            z = D @ ww
            return B @ np.column_stack([(D - z[:, None]) / tot, atoms(xx, m, tau, 1) * ww])
        opt = least_squares(
            fun,
            np.r_[np.maximum(w, 1e-12), x],
            jac=jac,
            bounds=(np.r_[np.zeros(k), np.full(k, L)], np.r_[np.full(k, np.inf), np.full(k, U)]),
            x_scale='jac',
            ftol=1e-12,
            xtol=1e-13,
            gtol=1e-10,
            max_nfev=300,
        )
        w = opt.x[:k]
        x = opt.x[k:]
        w = np.maximum(w, 0)
        w /= w.sum()
        z = atoms(x, m, tau) @ w
        r = B @ (z - y)
        coef = B.T @ r
        # Resolve all sampled derivative sign changes; later independently audited.
        xx = np.linspace(L, U, 257)
        der = coef @ atoms(xx, m, tau, 1)
        roots = [L, U]
        for i in np.where(der[:-1] * der[1:] < 0)[0]:
            roots.append(
                brentq(
                    lambda t: float(coef @ atoms([t], m, tau, 1)[:, 0]),
                    xx[i],
                    xx[i + 1],
                    xtol=1e-14,
                ),
            )
        vals = coef @ (atoms(roots, m, tau) - y[:, None])
        j = np.argmin(vals)
        gap = max(0, float(r @ r - vals[j]))
        if gap < tol or outer == 11:
            break
        keep = w > 1e-10
        w = w[keep]
        x = x[keep]
        w /= w.sum()
        w = np.r_[w, 0.0]
        x = np.r_[x, roots[j]]
    return z, {
        'gap': gap,
        'outer': outer + 1,
        'success': bool(opt.success),
        'nodes': x.tolist(),
        'weights': w.tolist(),
    }


def simulate_budget(output, reps, nominal_budget):
    """Simulate all paired raw and reconstructed reports at one uniform shot count."""
    folder = output / str(nominal_budget)
    if reps < 1 or nominal_budget < 39:
        raise ValueError('Use positive repetitions and budgets of at least 39.')
    folder.mkdir(parents=True, exist_ok=False)
    ex, R, Om, g, rays, pred = setup()
    H, S = matrices(ex.zstar, m)
    meta = dict(
        m=m,
        L=L,
        U=U,
        tau=tau,
        time_condition=(m - 1) * tau * (U - L),
        occupied_energies=ex.mod['evals'][ex.mod['p'] > 0].tolist(),
        probabilities=ex.mod['p'][ex.mod['p'] > 0].tolist(),
        target=ex.trueE,
        minS=ex.minS,
        ritz_values=eigh(H, S, eigvals_only=True).tolist(),
        covariance_eigenvalues=eigh(Om, eigvals_only=True).tolist(),
        prediction=pred,
        settings=ex.Q,
        seed=SEED,
        repetitions=reps,
        requested_budgets=[nominal_budget],
        protocol=("Uniform allocation, exact covariances with a 1e-8 GLS ridge, "
                  "exact reconstruction metric, and zero pilot shots."),
    )
    (folder / 'geometry.json').write_text(json.dumps(meta, indent=2))
    np.savez(
        folder / 'geometry.npz',
        Omega=Om,
        g=g,
        rays=rays,
        zstar=ex.zstar,
        H=ex.mod['H'],
        psi=ex.mod['psi'],
    )
    n = nominal_budget // ex.Q * ex.Q
    ns = np.full(ex.Q, n // ex.Q)
    rows = []
    ys = []
    zs = []
    start = time.time()
    ex.rng = np.random.default_rng(np.random.SeedSequence([SEED, nominal_budget]))
    for j in range(reps):
        y = sum((r @ ex.sample(s, k) for r, s, k in zip(R, ex.settings, ns)))
        z, diagnostics = fit(y, Om / n)
        raw, reconstructed = eval_energy(y, m), eval_energy(z, m)
        rows.append(
            dict(
                rep=j,
                n=n,
                raw=float(np.clip(raw, L, U)),
                spectral=float(np.clip(reconstructed, L, U)),
                raw_clipped=int(raw < L or raw > U),
                spectral_clipped=int(reconstructed < L or reconstructed > U),
                target=ex.trueE,
                linear_raw=g @ (y - ex.zstar),
                linear_spectral=g @ (z - ex.zstar),
                gap=diagnostics['gap'],
                outer=diagnostics['outer'],
                solver_success=diagnostics['success'],
            ),
        )
        ys.append(y)
        zs.append(z)
        if (j + 1) % 500 == 0:
            print(
                nominal_budget,
                j + 1,
                'seconds',
                round(time.time() - start, 1),
                'maxgap',
                max((r['gap'] for r in rows)),
                flush=True,
            )
    pd.DataFrame(rows).to_csv(folder / f'trials_{n}.csv', index=False)
    np.savez_compressed(folder / f'moments_{n}.npz', y=ys, z=zs)
    return str(nominal_budget)
