"""Plot production-shot-scaled MSE and estimate the paired relative gain."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from .reconstruction import BUDGETS, SEED
from .protocol import SMOKE_REPS, RECONSTRUCTION_REPS


def analyze(data, figures, summaries, smoke):
    """Read every pair of energy reports and the model-derived asymptotic coefficients."""
    rows = []
    for N in BUDGETS:
        n = N // 39 * 39
        folder = data / str(N)
        a = pd.read_csv(folder / f'trials_{n}.csv')
        geometry = json.loads((folder / 'geometry.json').read_text())
        repetitions = geometry['repetitions']
        expected = SMOKE_REPS if smoke else RECONSTRUCTION_REPS
        if repetitions != expected or len(a) != expected:
            raise ValueError(f'Expected {expected} trials at {N}')
        prediction = geometry['prediction']
        V = prediction['raw']
        REC = V - prediction['gain']
        if rows:
            np.testing.assert_allclose(
                [V, REC],
                [rows[0]['GLS_prediction'], rows[0]['Reconstructed_prediction']],
                rtol=1e-12,
                atol=1e-13,
            )
        if list(a.rep) != list(range(repetitions)):
            raise ValueError(f'Missing or duplicate trials at {N}')
        if geometry['seed'] != SEED or geometry['requested_budgets'] != [N]:
            raise ValueError(f'Unexpected trial provenance at {N}')
        if not (a.n.eq(n).all() and np.isfinite(a[['raw', 'spectral', 'target']]).all().all()):
            raise ValueError(f'Invalid trial energies or counts at {N}')
        r = (a.raw - a.target).to_numpy()
        s = (a.spectral - a.target).to_numpy()
        x = n * r * r
        y = n * s * s
        k = len(a)
        c = t.ppf(1 - 0.05 / (2 * 2 * len(BUDGETS)), k - 1)
        row = dict(
            N=N,
            n=n,
            shots_per_setting=n // 39,
            reps=k,
            raw_mse=np.mean(r * r),
            rec_mse=np.mean(s * s),
        )
        for name, err, z, pred in [('GLS', r, x, V), ('Reconstructed', s, y, REC)]:
            se = z.std(ddof=1) / np.sqrt(k)
            mu = z.mean()
            row.update({
                name + '_scaled_mse': mu,
                name + '_se': se,
                name + '_lo': max(0, mu - c * se),
                name + '_hi': mu + c * se,
                name + '_prediction': pred,
                name + '_relative_error_pct': 100 * (mu / pred - 1),
                name + '_scaled_bias_squared': n * err.mean() ** 2,
                name + '_scaled_variance': n * err.var(ddof=0),
                name + '_largest_squared_error_share': z.max() / z.sum(),
            })
        ratio = y.mean() / x.mean()
        influence = y / y.mean() - x / x.mean()
        se_log = influence.std(ddof=1) / np.sqrt(k)
        c_gain = t.ppf(1 - 0.05 / (2 * len(BUDGETS)), k - 1)
        row.update(
            gain_pct=100 * (1 - ratio),
            gain_lo_pct=100 * (1 - ratio * np.exp(c_gain * se_log)),
            gain_hi_pct=100 * (1 - ratio * np.exp(-c_gain * se_log)),
            scaled_gain=np.mean(x - y),
            scaled_gain_se=np.std(x - y, ddof=1) / np.sqrt(k),
            solver_flags=int((~a.solver_success).sum()),
            max_solver_gap=a.gap.max(),
            mean_solver_gap=a.gap.mean(),
            gap_above_tolerance=int((a.gap >= 1e-06).sum()),
            max_outer=int(a.outer.max()),
            outer_limit_count=int((a.outer == 12).sum()),
            raw_clipped=int(a.raw_clipped.sum()),
            rec_clipped=int(a.spectral_clipped.sum()),
        )
        audit_path = folder / 'audit.json'
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())['continuous_projection_audit'][0]
            row.update(
                numerical_scaled_MSE_bound=audit['scaled_MSE_numerical_error_bound'],
                positive_overlap_margin=audit['positive_overlap_margin'],
                max_continuous_gap_bound=audit['max_continuous_gap_bound'],
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(summaries / 'reconstruction.csv', index=False)
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 13,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.family': 'DejaVu Sans',
    })
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout='constrained')
    for name, color, marker in [('GLS', '#355c9a', 'o'), ('Reconstructed', '#a93d78', 's')]:
        mu = summary[name + '_scaled_mse']
        lo = summary[name + '_lo']
        hi = summary[name + '_hi']
        ax.errorbar(
            summary.n,
            mu,
            yerr=[mu - lo, hi - mu],
            label=name,
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.5,
            capsize=3,
            elinewidth=1.1,
        )
    ax.axhline(V, color='#355c9a', linestyle='--', linewidth=1.0, label=f'$V={V:.3f}$')
    ax.axhline(REC, color='#a93d78', linestyle=':', linewidth=1.3, label=f'$V-\\Delta={REC:.3f}$')
    ax.set_xscale('log')
    ax.set_xlabel('$n$ (shots)')
    ax.set_ylabel('$n\\widehat{\\operatorname{MSE}}$')
    ax.grid(axis='y', alpha=0.18)
    ax.spines[['top', 'right']].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index('GLS'), labels.index('Reconstructed')] + [i for i, label in enumerate(
        labels,
    ) if label not in ['GLS', 'Reconstructed']]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc='center right',
        frameon=False,
        ncol=2,
        fontsize=10,
    )
    fig.savefig(figures / 'controlled_reconstruction_extended.pdf')
    fig.savefig(figures / 'controlled_reconstruction_extended.png', dpi=220)
    plt.close(fig)
