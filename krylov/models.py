"""Spin and Hubbard Hamiltonians, exact sign measurements and GLS estimators."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

MODEL_DIR = Path(__file__).resolve().parents[1] / 'reference_models'
SIGMA = {
    'I': np.eye(2, dtype=complex),
    'X': np.array([[0, 1], [1, 0]], complex),
    'Y': np.array([[0, -1j], [1j, 0]], complex),
    'Z': np.diag([1.0, -1.0]).astype(complex),
}


def pauli(string):
    p = np.array([[1]], complex)
    for a in string:
        p = np.kron(p, SIGMA[a])
    return p


def model(name):
    """Construct a normalized Hamiltonian and reference state in its fixed eigenbasis."""
    if name not in {'xxz4_sparse', 'xxz4_dense', 'xxz6_sparse', 'hubbard3_sparse', 'hubbard3_dense'}:
        raise ValueError(f'Unknown model and reference state: {name}')
    if name.startswith('xxz'):
        n = 4 if name.startswith('xxz4') else 6
        terms = []
        for i in range(n - 1):
            for op, coef in [('X', 0.28), ('Y', 0.27), ('Z', 0.23)]:
                s = ['I'] * n
                s[i] = op
                s[i + 1] = op
                terms.append((''.join(s), coef * (1 + 0.08 * i)))
        for i in range(n):
            s = ['I'] * n
            s[i] = 'Z'
            terms.append((''.join(s), 0.11 * (-1) ** i * (1 + 0.06 * i)))
        tau = 2.55 if n == 4 else 2.9
    elif name.startswith('hubbard3'):
        # Jordan-Wigner (up 0,1,2, down 3,4,5); particle-hole Hubbard
        n = 6
        terms = []
        for start in [0, 3]:
            for i in range(2):
                q = start + i
                for op in ['X', 'Y']:
                    s = ['I'] * n
                    s[q] = op
                    s[q + 1] = op
                    terms.append((''.join(s), -0.34))
        for i in range(3):
            s = ['I'] * n
            s[i] = 'Z'
            s[3 + i] = 'Z'
            terms.append((''.join(s), 0.48))
        tau = 1.18
    else:
        raise ValueError(name)
    names = [x for x, a in terms]
    weights = np.array([a for x, a in terms], float)
    W = float(np.sum(np.abs(weights)))
    weights /= W
    tau *= W
    H = np.zeros((2 ** n, 2 ** n), complex)
    ps = []
    for s, b in zip(names, weights):
        P = pauli(s)
        ps.append(P)
        H += b * P
    fixture = MODEL_DIR / (name.split('_')[0] + '.npz')
    with np.load(fixture, allow_pickle=False) as saved:
        if not np.allclose(H, saved['H'], rtol=0, atol=1e-14):
            raise ValueError(f'Hamiltonian disagrees with the saved eigenbasis in {fixture.name}')
        energies = saved['evals'].copy(order='K')
        V = saved['evecs'].copy(order='K')
    if name.endswith('sparse'):
        inds = [0, 2, 6, 13] if n == 4 else [0, 9, 24, 53]
        p = np.zeros(len(energies))
        pp = np.array([0.31, 0.28, 0.23, 0.18]) if n == 4 else np.array([0.3, 0.26, 0.25, 0.19])
        p[inds] = pp
    elif name.endswith('dense'):
        p = np.ones(len(energies))
        p *= 1 + 0.4 * np.cos(np.arange(len(energies)) * 1.137)
        p /= p.sum()
    else:
        raise ValueError(name)
    psi = V @ (np.sqrt(p) * np.exp(1j * 0.31 * np.arange(len(p))))
    psi /= np.linalg.norm(psi)
    return dict(
        name=name,
        nq=n,
        H=H,
        evals=energies,
        evecs=V,
        psi=psi,
        beta=weights,
        Pauli=ps,
        names=names,
        W=1.0,
        tau=tau,
        p=p,
    )


def matrices(z, m):
    """Assemble the Hermitian Toeplitz Hamiltonian and overlap matrices from moments."""
    h0 = z[0]
    S = np.eye(m, dtype=complex)
    H = np.eye(m, dtype=complex) * h0
    for l in range(1, m):
        k = 1 + 4 * (l - 1)
        s = z[k] + 1j * z[k + 2]
        h = z[k + 1] + 1j * z[k + 3]
        for i in range(m - l):
            S[i, i + l] = s
            S[i + l, i] = np.conj(s)
            H[i, i + l] = h
            H[i + l, i] = np.conj(h)
    return (H, S)


def eval_energy(z, m):
    """Report the lowest Ritz energy in [-1, 1], with zero on overlap or solver failure."""
    H, S = matrices(z, m)
    if np.min(eigh(S, eigvals_only=True)) < 1e-08:
        return 0.0
    try:
        E = eigh(H, S, eigvals_only=True, check_finite=False)[0]
        return float(np.clip(E, -1.0, 1.0))
    except (ValueError, np.linalg.LinAlgError):
        return 0.0


def eig_gradient(z, m):
    """Compute the Ritz derivative if the overlap and gap pass the practical pilot cutoffs."""
    H, S = matrices(z, m)
    if np.min(eigh(S, eigvals_only=True)) < 0.001:
        return None
    try:
        Es, V = eigh(H, S, check_finite=False)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if Es[1] - Es[0] < 1e-05:
        return None
    c = V[:, 0]
    E = Es[0]
    g = np.zeros(len(z))
    g[0] = sum(np.abs(c) ** 2)
    for l in range(1, m):
        r = np.sum(np.conj(c[:-l]) * c[l:])
        idx = 1 + 4 * (l - 1)
        g[idx] = -2 * E * r.real
        g[idx + 1] = 2 * r.real
        g[idx + 2] = 2 * E * r.imag
        g[idx + 3] = -2 * r.imag
    return g


def covar(mu, kind):
    if kind == 'diag':
        return np.array([[max(1 - mu[0] * mu[0], 0)]])
    s, b, t = mu
    return np.array([
        [1 - s * s, t - s * b, b - s * t],
        [t - s * b, 1 - b * b, s - b * t],
        [b - s * t, s - b * t, 1 - t * t],
    ])


@dataclass
class Setting:
    kind: str
    lag: int
    j: int
    quadrature: int
    p: np.ndarray
    mean: np.ndarray
    Gamma: np.ndarray
    R: np.ndarray


class Experiment:
    """Exact measurement probabilities and GLS operations for a fixed Krylov subspace."""

    def __init__(self, specification, m, seed=888, shrink_c=2.0, working_ridge=1e-05):
        if not np.isfinite(shrink_c) or shrink_c <= 0:
            raise ValueError('shrink_c must be positive and finite')
        if not np.isfinite(working_ridge) or working_ridge < 0:
            raise ValueError('working_ridge must be nonnegative and finite')
        self.shrink_c = float(shrink_c)
        self.working_ridge = float(working_ridge)
        self.mod = specification
        self.m = m
        self.J = len(self.mod['Pauli'])
        self.Q = self.J * (2 * m - 1)
        self.rng = np.random.default_rng(seed)
        self.psi = [None] * m
        V = self.mod['evecs']
        ev = self.mod['evals']
        c = V.conj().T @ self.mod['psi']
        for l in range(m):
            self.psi[l] = V @ (c * np.exp(-1j * l * self.mod['tau'] * ev))
        self.zstar = np.zeros(4 * m - 3)
        self.zstar[0] = np.real(np.vdot(self.psi[0], self.mod['H'] @ self.psi[0]))
        for l in range(1, m):
            idx = 1 + 4 * (l - 1)
            s = np.vdot(self.psi[0], self.psi[l])
            h = np.vdot(self.psi[0], self.mod['H'] @ self.psi[l])
            self.zstar[idx:idx + 4] = [s.real, h.real, s.imag, h.imag]
        self.trueE = eval_energy(self.zstar, m)
        self.minS = float(np.min(eigh(matrices(self.zstar, m)[1], eigvals_only=True)))
        self.settings = []
        self.block_indices = [[] for _ in range(m)]
        self.pdim = 3 * self.J + 2
        self.A = np.zeros((4, self.pdim))
        self.A[0, self.J] = 1
        self.A[2, self.J + 1] = 1
        self.A[1, self.J + 2:self.J + 2 + self.J] = self.mod['beta']
        self.A[3, 2 * self.J + 2:2 * self.J + 2 + self.J] = self.mod['beta']
        for j, P in enumerate(self.mod['Pauli']):
            mu = np.real(np.vdot(self.psi[0], P @ self.psi[0]))
            p = np.array([(1 - mu) / 2, (1 + mu) / 2])
            R = np.zeros((1, 1))
            R[0, 0] = 1
            st = Setting('diag', 0, j, -1, p, np.array([mu]), covar(np.array([mu]), 'diag'), R)
            self.block_indices[0].append(len(self.settings))
            self.settings.append(st)
        for l in range(1, m):
            s = np.vdot(self.psi[0], self.psi[l])
            for q in range(2):
                for j, P in enumerate(self.mod['Pauli']):
                    t = np.vdot(self.psi[0], P @ self.psi[l])
                    b = (np.real(np.vdot(self.psi[0], P @ self.psi[0])) + np.real(
                        np.vdot(self.psi[l], P @ self.psi[l]),
                    )) / 2
                    sq = s.real if q == 0 else s.imag
                    tq = t.real if q == 0 else t.imag
                    pr = np.array(
                        [(1 + a * sq + bb * b + a * bb * tq) / 4 for a, bb in [
                            (-1, -1),
                            (-1, 1),
                            (1, -1),
                            (1, 1),
                        ]],
                    )
                    if min(pr) < -1e-09:
                        raise ValueError((self.mod['name'], m, l, q, j, pr))
                    pr = np.clip(pr, 0, None)
                    pr = pr / pr.sum()
                    R = np.zeros((3, self.pdim))
                    R[0, self.J + q] = 1
                    R[1, j] = 1
                    R[2, self.J + 2 + q * self.J + j] = 1
                    mu = np.array([sq, b, tq])
                    st = Setting('joint', l, j, q, pr, mu, covar(mu, 'joint'), R)
                    self.block_indices[l].append(len(self.settings))
                    self.settings.append(st)
        assert len(self.settings) == self.Q

    def sample(self, st, n):
        if st.kind == 'diag':
            npos = self.rng.binomial(int(n), st.p[1])
            return np.array([2 * npos / n - 1.0])
        cnt = self.rng.multinomial(int(n), st.p)
        return cnt @ np.array([[-1, -1, 1], [-1, 1, -1], [1, -1, -1], [1, 1, 1]], float) / n

    def pilot(self, Np):
        n = np.full(self.Q, Np // self.Q, dtype=int)
        n[:Np - n.sum()] += 1
        obs = []
        covs = []
        for st, ni in zip(self.settings, n):
            o = self.sample(st, ni)
            obs.append(o)
            T = covar(o, st.kind)
            alpha = min(1.0, self.shrink_c / np.sqrt(max(ni, 1)))
            T = (1 - alpha) * T + alpha * np.eye(T.shape[0])
            T += min(self.working_ridge, 1.0 / ni) * np.eye(T.shape[0])
            covs.append(T)
        return (n, obs, covs)

    def block_info(self, ns, bs, covs, ell):
        ids = self.block_indices[ell]
        if ell == 0:
            means = np.array([bs[j][0] for j in ids])
            z = float(self.mod['beta'] @ means)
            variance = np.sum([self.mod['beta'][j] ** 2 * covs[j][0, 0] / ns[j] for j in ids])
            return (np.array([z]), np.array([[variance]]))
        info = np.zeros((self.pdim, self.pdim))
        rhs = np.zeros(self.pdim)
        for k in ids:
            st = self.settings[k]
            R = st.R
            GinR = np.linalg.solve(covs[k], R)
            info += ns[k] * (R.T @ GinR)
            rhs += ns[k] * (R.T @ np.linalg.solve(covs[k], bs[k]))
        try:
            param = np.linalg.solve(info, rhs)
            QQ = np.linalg.solve(info, self.A.T)
        except np.linalg.LinAlgError:
            info += 1e-07 * np.eye(self.pdim)
            param = np.linalg.solve(info, rhs)
            QQ = np.linalg.solve(info, self.A.T)
        return (self.A @ param, self.A @ QQ)

    def gls(self, ns, bs, covs):
        z = np.zeros(len(self.zstar))
        Cov = np.zeros((len(z), len(z)))
        for ell in range(self.m):
            zb, Sb = self.block_info(ns, bs, covs, ell)
            ids = [0] if ell == 0 else list(range(1 + 4 * (ell - 1), 1 + 4 * ell))
            z[ids] = zb
            Cov[np.ix_(ids, ids)] = Sb
        return (z, 0.5 * (Cov + Cov.T))

    def direct(self, ns, bs):
        z = np.zeros(len(self.zstar))
        z[0] = np.dot(self.mod['beta'], [bs[j][0] for j in self.block_indices[0]])
        for l in range(1, self.m):
            k = 1 + 4 * (l - 1)
            ids = self.block_indices[l]
            for q in range(2):
                sel = [a for a in ids if self.settings[a].quadrature == q]
                mean = sum((ns[a] * bs[a][0] for a in sel)) / sum((ns[a] for a in sel))
                ham = sum((self.mod['beta'][self.settings[a].j] * bs[a][2] for a in sel))
                z[k + 2 * q] = mean
                z[k + 1 + 2 * q] = ham
        return z

    def _design_scores(self, proportions, covs, g):
        # Fast block-specific linear algebra; scores from c-optimal design derivative.
        grad = np.zeros(self.Q)
        V = 0.0
        for ell, ids in enumerate(self.block_indices):
            if ell == 0:
                for j in ids:
                    grad[j] = (g[0] * self.mod['beta'][j]) ** 2 * covs[j][0, 0] / max(
                        proportions[j],
                        1e-12,
                    ) ** 2
                    V += (g[0] * self.mod['beta'][j]) ** 2 * covs[j][0, 0] / max(
                        proportions[j],
                        1e-12,
                    )
                continue
            info = np.zeros((self.pdim, self.pdim))
            Is = {}
            for k in ids:
                st = self.settings[k]
                T = st.R.T @ np.linalg.solve(covs[k], st.R)
                Is[k] = T
                info += proportions[k] * T
            try:
                x = np.linalg.solve(info, self.A.T @ g[1 + 4 * (ell - 1):1 + 4 * ell])
            except np.linalg.LinAlgError:
                return (np.full(self.Q, 1.0), 1000000000.0)
            V += float(g[1 + 4 * (ell - 1):1 + 4 * ell] @ self.A @ x)
            for k in ids:
                grad[k] = x @ Is[k] @ x
        return (grad, V)

    def allocate(self, Nf, covs, g, iterations=22, explore=0.16):
        """Perform the finite multiplicative updates used in the seven-case comparison."""
        if g is None:
            w = np.full(self.Q, 1 / self.Q)
        else:
            w = np.full(self.Q, 1 / self.Q)
            for j in range(iterations):
                grad, V = self._design_scores(w, covs, g)
                score = np.sqrt(np.maximum(grad, 1e-20))
                raw = w * score
                if np.sum(raw) < 1e-15:
                    break
                raw /= sum(raw)
                w = explore / self.Q + (1 - explore) * raw
        x = Nf * w
        ns = np.floor(x).astype(int)
        for k in np.argsort(x - ns)[::-1][:Nf - ns.sum()]:
            ns[k] += 1
        assert sum(ns) == Nf and ns.min() >= 2, (ns.min(), self.Q, Nf)
        return (ns, w)



def gls_maps(experiment, counts, covariances):
    """Return each setting's linear map from its mean sign record to the GLS moments.

    Each positive lag has its own block of shared means. A setting at lag
    zero contributes its Pauli coefficient directly to the diagonal energy.
    """
    maps = [np.zeros((len(experiment.zstar), len(st.mean))) for st in experiment.settings]
    for setting_id in experiment.block_indices[0]:
        term = experiment.settings[setting_id].j
        maps[setting_id][0, 0] = experiment.mod["beta"][term]

    for lag, ids in enumerate(experiment.block_indices[1:], start=1):
        precision_design = {
            k: np.linalg.solve(covariances[k], experiment.settings[k].R) for k in ids
        }
        information = sum(
            counts[k] * experiment.settings[k].R.T @ precision_design[k] for k in ids
        )
        moment_map = np.linalg.solve(information, experiment.A.T).T
        block = slice(1 + 4 * (lag - 1), 1 + 4 * lag)
        for k in ids:
            maps[k][block] = moment_map @ (counts[k] * precision_design[k].T)
    return maps
