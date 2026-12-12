"""Pilot-learned shot allocation on a four-spin product state, m = 3, tau = 6."""

import csv
import json
from functools import lru_cache

import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize, minimize_scalar

from .models import pauli as pauli_product
from .protocol import ALLOCATION_BUDGETS as BUDGETS, ALLOCATION_SEED

J = 13
L = 2
Q = 65
M = 3
EPS = 0.16
KAPPA = 1e-06


def make_model():
    """Build the four-spin Hamiltonian, Pauli terms and normalized product state."""
    words = []
    coeff = []
    for j in range(3):
        for P, c in [('X', 0.28), ('Y', 0.27), ('Z', 0.23)]:
            s = ['I'] * 4
            s[j] = P
            s[j + 1] = P
            words.append(''.join(s))
            coeff.append((1 + 0.08 * j) * c)
    for j in range(4):
        s = ['I'] * 4
        s[j] = 'Z'
        words.append(''.join(s))
        coeff.append(0.11 * (-1) ** j * (1 + 0.06 * j))
    assert len(coeff) == J
    denom = np.sum(np.abs(coeff))
    alpha = np.array(coeff) / denom
    terms = np.stack([pauli_product(w) for w in words])
    h = np.einsum('k,kij->ij', alpha, terms)
    angles = np.pi * np.array([0.2, 0.8, 0.3, 0.7])
    phases = 0.19 + 0.23 * np.arange(4)
    psi = np.array([1.0 + 0j])
    for angle, phase in zip(angles, phases):
        psi = np.kron(psi, np.array([np.cos(angle / 2), np.exp(1j * phase) * np.sin(angle / 2)]))
    assert np.isclose(np.vdot(psi, psi), 1)
    return (h, terms, alpha, psi, denom, words)


def joint_prob(u, b, t):
    ab = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    a = ab[:, 0]
    v = ab[:, 1]
    prob = (1 + a * u + v * b + a * v * t) / 4
    if np.min(prob) < -1e-12:
        raise ValueError('Invalid joint probability ' + str(prob))
    prob = np.maximum(prob, 0)
    prob /= prob.sum()
    return prob


def true_record_cov(u, b, t):
    return np.array([
        [1 - u * u, t - u * b, b - u * t],
        [t - u * b, 1 - b * b, u - b * t],
        [b - u * t, u - b * t, 1 - t * t],
    ])


def make_settings(h, terms, psi, tau=6.0):
    """Construct 13 direct and 52 joint measurement settings."""
    eig, U = la.eigh(h)
    start = U.conj().T @ psi
    mu = np.real(np.einsum('i,kij,j->k', psi.conj(), terms, psi))
    settings = []
    for k in range(J):
        settings.append({
            'lag': -1,
            'k': k,
            'basis': 'Z0',
            'mu': mu[k],
            'gamma': np.array([[1 - mu[k] ** 2]]),
            'prob': np.array([(1 - mu[k]) / 2, (1 + mu[k]) / 2]),
        })
    for lag in range(L):
        live = U @ (np.exp(-1j * (lag + 1) * tau * eig) * start)
        sl = np.vdot(psi, live)
        cross = np.einsum('i,kij,j->k', psi.conj(), terms, live)
        b = (mu + np.real(np.einsum('i,kij,j->k', live.conj(), terms, live))) / 2
        for basis in (0, 1):
            for k in range(J):
                u = sl.real if basis == 0 else sl.imag
                t = cross[k].real if basis == 0 else cross[k].imag
                prob = joint_prob(u, b[k], t)
                settings.append({
                    'lag': lag,
                    'k': k,
                    'basis': 'X' if basis == 0 else 'Y',
                    'u': u,
                    'b': b[k],
                    't': t,
                    'gamma': true_record_cov(u, b[k], t),
                    'prob': prob,
                })
    assert len(settings) == Q
    return settings


def toeplitz_matrices(s, h):
    S = np.eye(M, dtype=complex)
    H = np.eye(M, dtype=complex) * h[0]
    for l in (1, 2):
        for i in range(M - l):
            S[i, i + l] = s[l - 1]
            S[i + l, i] = np.conj(s[l - 1])
            H[i, i + l] = h[l]
            H[i + l, i] = np.conj(h[l])
    return (H, S)


def z_matrices(z):
    s = [z[1] + 1j * z[3], z[5] + 1j * z[7]]
    h = [z[0], z[2] + 1j * z[4], z[6] + 1j * z[8]]
    return toeplitz_matrices(s, h)


def energy_gradient(z, need_gradient=True):
    H, S = z_matrices(z)
    sval = la.eigvalsh(S)
    if sval[0] <= 0:
        raise ValueError('S indefinite')
    evals, vecs = la.eigh(H, S)
    E = float(evals[0])
    c = vecs[:, 0]
    if not need_gradient:
        return (E, None, float(sval[0]), float(evals[1] - E))
    g = np.empty(9)
    g[0] = float(np.vdot(c, c).real)
    for lag in (1, 2):
        o = np.vdot(c[:-lag], c[lag:])
        g[4 * lag - 3] = -E * 2 * o.real
        g[4 * lag - 2] = 2 * o.real
        g[4 * lag - 1] = E * 2 * o.imag
        g[4 * lag] = -2 * o.imag
    return (E, g, float(sval[0]), float(evals[1] - E))


def coefficients(alpha, g):
    d0 = alpha * g[0]
    ds = []
    for lag in range(L):
        j = 1 + 4 * lag
        d = np.zeros(2 + 3 * J)
        d[0] = g[j]
        d[1] = g[j + 2]
        d[2 + J:2 + 2 * J] = alpha * g[j + 1]
        d[2 + 2 * J:2 + 3 * J] = alpha * g[j + 3]
        ds.append(d)
    return (d0, ds)


def block_indices(b, k):
    return np.array([b, 2 + k, 2 + J * (b + 1) + k], dtype=int)
INDICES = np.array([[block_indices(b, k) for k in range(J)] for b in (0, 1)]).reshape(2 * J, 3)
SCORES = np.array([[-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])


def sample_means(settings, ns, rng, need_cov):
    means = []
    covs = []
    for q, (setting, n) in enumerate(zip(settings, ns)):
        if n < 1:
            raise ValueError('Zero shots')
        if q < J:
            ones = rng.binomial(int(n), float(setting['prob'][1]))
            v = 2 * ones / n - 1
            means.append(np.array([v]))
            if need_cov:
                covs.append(np.array([[max(0, (1 - v * v) * n / (n - 1))]]))
        else:
            counts = rng.multinomial(int(n), setting['prob'])
            v = counts @ SCORES / n
            means.append(v)
            if need_cov:
                u, b, t = v
                gamma = true_record_cov(u, b, t) * n / (n - 1)
                covs.append(gamma)
    return (means, covs)


def weights_from_pilot(covs):
    inverse = []
    for cov in covs:
        eig, U = la.eigh(cov)
        inverse.append(U * np.reciprocal(np.clip(eig, KAPPA, 3.0)) @ U.T)
    return inverse


def information_blocks(invs):
    # Weighted normal-equation contributions for the two independent lags.
    blocks = []
    for lag in (0, 1):
        arr = np.zeros((2 * J, 2 + 3 * J, 2 + 3 * J))
        for idx in range(2 * J):
            q = J + lag * 2 * J + idx
            inds = INDICES[idx]
            arr[idx][np.ix_(inds, inds)] = invs[q]
        blocks.append(arr)
    return blocks


def solve_design(w, d, inv, mats, return_gradient=True):
    """Return the linearized energy variance coefficient and its allocation derivative."""
    d0, ds = d
    x0 = d0 / np.array([t[0, 0] for t in inv[:J]]) / w[:J]
    f = float(d0 @ x0)
    if return_gradient:
        grad = np.empty(Q)
        grad[:J] = -d0 ** 2 / np.array([t[0, 0] for t in inv[:J]]) / w[:J] ** 2
    for lag in (0, 1):
        sl = slice(J + lag * 2 * J, J + (lag + 1) * 2 * J)
        # sum_i w_i D_i^T Gamma_i^-1 D_i
        Js = np.einsum('q,qij->ij', w[sl], mats[lag], optimize=True)
        xs = la.solve(Js, ds[lag], assume_a='pos', check_finite=False)
        f += float(ds[lag] @ xs)
        if return_gradient:
            picks = xs[INDICES]
            gammas = np.stack(inv[sl])
            grad[sl] = -np.einsum('qa,qab,qb->q', picks, gammas, picks)
    return (f, grad) if return_gradient else f


def fw_gap(w, grad):
    # min over w >= floor, sum=1 is floor everywhere + excess mass at min-gradient coord
    s = np.full(Q, EPS / Q)
    s[np.argmin(grad)] += 1 - EPS
    return float(grad @ (w - s))


def optimize_allocation(d, inv, mats, atol=0.001, maxiter=140):
    floor = EPS / Q
    w = np.full(Q, 1 / Q)
    # Cache same w across function, jac calls
    prev = [None, None, None]

    def value_and_gradient(x):
        if prev[0] is None or not np.array_equal(prev[0], x):
            v, g = solve_design(x, d, inv, mats)
            prev[:] = [x.copy(), v, g]
        return (prev[1], prev[2])
    # Enforce the simplex equality and the per-setting exploration floor.
    r = minimize(
        value_and_gradient,
        w,
        method='SLSQP',
        jac=True,
        bounds=[(floor, None)] * Q,
        constraints={
            'type': 'eq',
            'fun': lambda x: np.sum(x) - 1,
            'jac': lambda x: np.ones(Q),
        },
        options={'maxiter': maxiter, 'ftol': 1e-11, 'disp': False},
    )
    if np.all(np.isfinite(r.x)) and np.min(r.x) >= floor - 1e-08 and (abs(sum(r.x) - 1) < 1e-06):
        w = np.maximum(r.x, floor)
        w /= sum(w)
    f, g = solve_design(w, d, inv, mats)
    gap = fw_gap(w, g)
    if gap <= atol:
        return (w, gap, int(r.nit), True)
    # Frank-Wolfe line search, stopping at certificate. Safeguards against slow convergence.
    for it in range(200):
        s = np.full(Q, floor)
        s[np.argmin(g)] += 1 - EPS
        direction = s - w

        def along(x):
            return solve_design(w + x * direction, d, inv, mats, False)
        step = minimize_scalar(along, bounds=(0, 1), method='bounded', options={
            'xatol': 1e-06,
        }).x
        if step <= 1e-11:
            break
        w = w + step * direction
        f, g = solve_design(w, d, inv, mats)
        gap = fw_gap(w, g)
        if gap <= atol:
            return (w, gap, int(r.nit + it + 1), True)
    return (w, gap, int(r.nit + 200), False)


def estimate_z(means, ns, invs, alpha):
    """Fit the nine independent Toeplitz moments with the fixed GLS weights."""
    z = np.empty(9)
    z[0] = float(alpha @ np.array([x[0] for x in means[:J]]))
    for lag in (0, 1):
        base = J + lag * 2 * J
        Js = np.zeros((2 + 3 * J, 2 + 3 * J))
        rhs = np.zeros(2 + 3 * J)
        for localq in range(2 * J):
            q = base + localq
            ind = INDICES[localq]
            t = ns[q] * invs[q]
            Js[np.ix_(ind, ind)] += t
            rhs[ind] += t @ means[q]
        th = la.solve(Js, rhs, assume_a='pos', check_finite=False)
        j = 1 + 4 * lag
        z[j] = th[0]
        z[j + 1] = float(alpha @ th[2 + J:2 + 2 * J])
        z[j + 2] = th[1]
        z[j + 3] = float(alpha @ th[2 + 2 * J:2 + 3 * J])
    return z


def report_energy(z):
    try:
        e, _, smin, _ = energy_gradient(z, False)
        if not np.isfinite(e) or smin < 1e-08:
            return (0.0, True)
        return (float(np.clip(e, -1.0, 1.0)), False)
    except (ValueError, la.LinAlgError, FloatingPointError):
        return (0.0, True)


def largest_remainder(w, n):
    exact = np.asarray(w) * n
    counts = np.floor(exact).astype(int)
    remain = int(n - np.sum(counts))
    if remain:
        counts[np.argsort(-(exact - counts), kind='stable')[:remain]] += 1
    assert np.sum(counts) == n and np.all(counts >= 1)
    return counts


def pilot_counts(N):
    p = min(N // 2, Q * int(np.ceil(N ** (2 / 3) * np.log(N) ** (1 / 3) / Q)))
    counts = largest_remainder(np.full(Q, 1 / Q), p)
    return counts


def variance_coefficients(counts, d, true_inv, true_mats, pilot_inv, pilot_mats, n):
    w = counts / n
    vtrue = solve_design(w, d, true_inv, true_mats, False)
    vlearn = 0.0
    # Actual covariance of fitted GLS (including nuisance-system covariance)
    d0, ds = d
    vlearn += np.sum(d0 ** 2 * np.array([1 / g[0, 0] for g in true_inv[:J]]) / w[:J])
    for lag in (0, 1):
        sl = slice(J + lag * 2 * J, J + (lag + 1) * 2 * J)
        Jp = np.einsum('q,qij->ij', w[sl], pilot_mats[lag], optimize=True)
        sol = la.solve(Jp, ds[lag], assume_a='pos', check_finite=False)
        for local, q in enumerate(range(sl.start, sl.stop)):
            v = sol[INDICES[local]]
            t = pilot_inv[q] @ v
            vlearn += w[q] * float(t @ np.linalg.solve(true_inv[q], t))
    return (vtrue, vlearn)


def trial(N, settings, alpha, Estar, gtrue, true_inv, true_mats, Vstar, rng, solver_maxiter=140):
    """Draw a pilot and paired production outcomes, then score both energy estimates."""
    pcounts = pilot_counts(N)
    Np = int(pcounts.sum())
    n = N - Np
    pilot_mean, pilot_cov = sample_means(settings, pcounts, rng, True)
    p_inv = weights_from_pilot(pilot_cov)
    p_mats = information_blocks(p_inv)
    zp = estimate_z(pilot_mean, pcounts, p_inv, alpha)
    accepted = False
    solved = False
    gap = float('nan')
    nit = 0
    th = 1 / np.log(Np + np.e)
    try:
        _, gp, smin, egap = energy_gradient(zp)
        accepted = smin > th and egap > th and (np.linalg.norm(gp) <= 1 / th)
    except (ValueError, la.LinAlgError):
        pass
    wlearn = np.full(Q, 1 / Q)
    if accepted:
        dl = coefficients(alpha, gp)
        wtry, gap, nit, solved = optimize_allocation(
            dl,
            p_inv,
            p_mats,
            Np ** (-0.5),
            solver_maxiter,
        )
        if solved:
            wlearn = wtry
    nl = largest_remainder(wlearn, n)
    nu = largest_remainder(np.full(Q, 1 / Q), n)
    # Pair the policies on the minimum count at each setting and sample the excess independently.
    lmeans = []
    umeans = []
    for q, setting in enumerate(settings):
        common = min(nl[q], nu[q])
        absl = int(nl[q] - common)
        absu = int(nu[q] - common)
        if q < J:
            chance = float(setting['prob'][1])
            x0 = rng.binomial(common, chance)
            l = x0 + (rng.binomial(absl, chance) if absl else 0)
            u = x0 + (rng.binomial(absu, chance) if absu else 0)
            lmeans.append(np.array([2 * l / nl[q] - 1.0]))
            umeans.append(np.array([2 * u / nu[q] - 1.0]))
        else:
            c0 = rng.multinomial(common, setting['prob'])
            lc = c0 + (rng.multinomial(absl, setting['prob']) if absl else 0)
            uc = c0 + (rng.multinomial(absu, setting['prob']) if absu else 0)
            lmeans.append(lc @ SCORES / nl[q])
            umeans.append(uc @ SCORES / nu[q])
    zl = estimate_z(lmeans, nl, p_inv, alpha)
    zu = estimate_z(umeans, nu, p_inv, alpha)
    el, failedl = report_energy(zl)
    eu, failedu = report_energy(zu)
    d = coefficients(alpha, gtrue)
    vtrue, vlearn = variance_coefficients(nl, d, true_inv, true_mats, p_inv, p_mats, n)
    return {
        'N': N,
        'Np': Np,
        'n': n,
        'pilot_accepted': accepted,
        'allocation_certified': solved,
        'optimization_gap': gap,
        'optimization_iters': nit,
        'uniform_fallback': not (accepted and solved),
        'energy_learned': el,
        'energy_uniform': eu,
        'error2_learned': (el - Estar) ** 2,
        'error2_uniform': (eu - Estar) ** 2,
        'energy_failed_learned': failedl,
        'energy_failed_uniform': failedu,
        'normalized_first_order_true_allocation': vtrue / Vstar,
        'normalized_first_order_fitted_gls': vlearn / Vstar,
        'pilot_cost_fraction': Np / N,
        'counts_learned': nl.tolist(),
        'counts_uniform': nu.tolist(),
    }


@lru_cache(maxsize=1)
def setup():
    """Compute exact probabilities and the known-information allocation benchmark."""
    h, terms, alpha, psi, denom, words = make_model()
    settings = make_settings(h, terms, psi)
    true_inv = [np.linalg.inv(s['gamma']) for s in settings]
    cov_min = min((np.linalg.eigvalsh(s['gamma'])[0] for s in settings))
    true_mats = information_blocks(true_inv)
    zero_means = [np.array([s['mu']]) if q < J else np.array([s['u'], s['b'], s['t']]) for q, s in enumerate(
        settings,
    )]
    zstar = estimate_z(zero_means, np.ones(Q, dtype=int), true_inv, alpha)
    E, g, smin, egap = energy_gradient(zstar)
    d = coefficients(alpha, g)
    wo, gap, nit, cert = optimize_allocation(d, true_inv, true_mats, atol=1e-07, maxiter=500)
    Vstar = solve_design(wo, d, true_inv, true_mats, False)
    vunif = solve_design(np.full(Q, 1 / Q), d, true_inv, true_mats, False)
    return (settings, alpha, E, g, true_inv, true_mats, Vstar, {
        'W0': denom,
        'mincov': cov_min,
        'Smin': smin,
        'ritz_gap': egap,
        'Estar': E,
        'Vstar': Vstar,
        'Vuniform': vunif,
        'oracle_gap': gap,
        'oracle_certified': cert,
        'oracle_iters': nit,
        'words': words,
    })


def verify_model():
    """Check the probability model, shot accounting, derivatives and reference coefficient."""
    h, terms, alpha, psi, scale, words = make_model()
    settings = make_settings(h, terms, psi)
    assert len(settings) == 65 and J == 13
    assert abs(scale - 3.0068) < 1e-12
    covdiff = 0.0
    meandiff = 0.0
    for q, s in enumerate(settings):
        if q < J:
            v = np.array([-1, 1])
            p = s['prob']
            mu = p @ v
            cv = p @ (v - mu) ** 2
            meandiff = max(meandiff, abs(mu - s['mu']))
            covdiff = max(covdiff, abs(cv - s['gamma'][0, 0]))
        else:
            mean = s['prob'] @ SCORES
            cov = (SCORES - mean).T @ (s['prob'][:, None] * (SCORES - mean))
            meandiff = max(meandiff, np.linalg.norm(mean - [s['u'], s['b'], s['t']], ord=np.inf))
            covdiff = max(covdiff, np.linalg.norm(cov - s['gamma'], ord=np.inf))
    assert meandiff < 1e-12 and covdiff < 1e-12
    settings, alpha, E, g, inv, mats, Vstar, info = setup()
    assert abs(Vstar - 20.69384678) < 0.0001
    assert abs(info['Smin'] - 0.158146) < 1e-05
    assert abs(info['ritz_gap'] - 0.328006) < 1e-05
    assert abs(info['mincov'] - 0.21617) < 1e-05
    for N, Np in [(80000, 4225), (1280000, 28470), (20480000, 191880)]:
        assert pilot_counts(N).sum() == Np
    exact_means = [np.array([s['mu']]) if q < J else np.array([s['u'], s['b'], s['t']]) for q, s in enumerate(
        settings,
    )]
    z = estimate_z(exact_means, np.ones(65, dtype=int), inv, alpha)
    dh = 1e-06
    maxgraderr = 0
    for k in range(len(g)):
        vec = np.zeros(len(g))
        vec[k] = dh
        fd = (energy_gradient(z + vec, False)[0] - energy_gradient(z - vec, False)[0]) / (2 * dh)
        maxgraderr = max(maxgraderr, abs(fd - g[k]))
    assert maxgraderr < 1e-07
    d = coefficients(alpha, g)
    w = np.full(Q, 1 / Q)
    _, grad = solve_design(w, d, inv, mats)
    direction = np.sin(np.arange(Q))
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    fp = solve_design(w + 1e-06 * direction, d, inv, mats, False)
    fm = solve_design(w - 1e-06 * direction, d, inv, mats, False)
    err = abs((fp - fm) / 2e-06 - grad @ direction)
    assert err < 1e-07
    print(
        'VALIDATED:',
        {
            'num_settings': 65,
            'num_pauli': 13,
            'joint_mean_max_error': meandiff,
            'joint_cov_max_error': covdiff,
            'energy_gradient_max_error': maxgraderr,
            'design_directional_derivative_error': err,
            'Vstar': Vstar,
            'min_cov_eig': info['mincov'],
        },
    )


def simulate_budget(output, budget, repetitions):
    """Generate the seed-indexed trial CSV for one total shot budget."""
    settings, alpha, energy, gradient, inverse, blocks, optimum, _ = setup()
    path = output / f"trials_{budget}.csv"
    with path.open("x", newline="") as stream:
        writer = None
        for index in range(repetitions):
            entropy = [ALLOCATION_SEED, budget, index]
            rng = np.random.default_rng(np.random.SeedSequence(entropy))
            row = trial(budget, settings, alpha, energy, gradient, inverse, blocks, optimum, rng)
            row["trial"] = index
            row["seed_entropy"] = str(entropy)
            for column in ("counts_learned", "counts_uniform"):
                row[column] = json.dumps(row[column])
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    return str(budget)


def combine_budgets(output):
    """Write the common model and ordered trial table used by both allocation figures."""
    model = setup()[-1]
    (output / "model_validation.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    with (output / "trial_results.csv").open("x", newline="") as combined:
        writer = None
        for budget in BUDGETS:
            with (output / f"trials_{budget}.csv").open(newline="") as source:
                reader = csv.DictReader(source)
                if writer is None:
                    writer = csv.DictWriter(combined, fieldnames=reader.fieldnames)
                    writer.writeheader()
                writer.writerows(reader)
