"""Learned-allocation convergence, variance diagnostic and paired confidence intervals."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from .protocol import SMOKE_REPS, allocation_repetitions

BUDGET_LABELS = {
    80000: '80k',
    160000: '160k',
    320000: '320k',
    640000: '640k',
    1280000: '1.28M',
    2560000: '2.56M',
    5120000: '5.12M',
    10240000: '10.24M',
    20480000: '20.48M',
}


def summarize(trials, model_path, smoke=False):
    """Aggregate paired losses and conditional variances at the nine declared budgets."""
    with open(model_path) as f:
        model = json.load(f)
    Vstar = float(model['Vstar'])
    grouped = {}
    with trials.open(newline='') as f:
        for row in csv.DictReader(f):
            N = int(row['N'])
            grouped.setdefault(N, []).append(row)
    budgets = sorted(grouped)
    if budgets != sorted(BUDGET_LABELS):
        raise ValueError(f'Expected all nine budgets, found {budgets}')
    summary = []
    for N in budgets:
        group = grouped[N]
        R = len(group)
        columns = ("error2_learned", "error2_uniform", "normalized_first_order_true_allocation",
                   "normalized_first_order_fitted_gls")
        for col in columns:
            if not all((np.isfinite(float(r[col])) for r in group)):
                raise ValueError(f'Invalid data for {col} at {N}')
        expected = SMOKE_REPS if smoke else allocation_repetitions(N)
        if R != expected or {int(r['trial']) for r in group} != set(range(expected)):
            raise ValueError(f'Expected {expected} distinct trial indices at N={N}')
        if not all((int(r['Np']) + int(r['n']) == N for r in group)):
            raise ValueError('Incorrect pilot accounting')
        # 18 mean estimates: two policies times nine budgets, Bonferroni adjustment.
        critical = student_t.ppf(1 - 0.05 / (2 * len(BUDGET_LABELS) * 2), R - 1)
        record = {
            'N': N,
            'trials': R,
            'Np': int(group[0]['Np']),
            'fallback_rate': np.mean([r['uniform_fallback'].lower() == 'true' for r in group]),
        }
        for name, col in [('learned', 'error2_learned'), ('uniform', 'error2_uniform')]:
            x = np.array([float(r[col]) * N / Vstar for r in group])
            mu = x.mean()
            half = critical * x.std(ddof=1) / np.sqrt(R)
            record[f'{name}_ratio'] = mu
            record[f'{name}_ratio_ci_low'] = max(0.0, mu - half)
            record[f'{name}_ratio_ci_high'] = mu + half
        # The two diagnostic curves both evaluate the variance of the *linearised*
        # energy error, including the same selected shot counts, with either true
        # GLS weights or trial-specific pilot-fitted GLS weights.
        for name, col in [
            ('exact', 'normalized_first_order_true_allocation'),
            ('pilot', 'normalized_first_order_fitted_gls'),
        ]:
            x = np.array([float(r[col]) for r in group])
            mu = x.mean()
            half = critical * x.std(ddof=1) / np.sqrt(R)
            record[f'{name}_variance_ratio'] = mu
            record[f'{name}_variance_ratio_ci_low'] = mu - half
            record[f'{name}_variance_ratio_ci_high'] = mu + half
        # paired squared-error difference, simultaneous 95% across nine comparisons
        d = np.array(
            [N / Vstar * (float(r['error2_uniform']) - float(r['error2_learned'])) for r in group],
        )
        ck = student_t.ppf(1 - 0.05 / (2 * len(BUDGET_LABELS)), R - 1)
        dm = d.mean()
        dh = ck * d.std(ddof=1) / np.sqrt(R)
        record['paired_scaled_gain'] = dm
        record['paired_gain_ci_low'] = dm - dh
        record['paired_gain_ci_high'] = dm + dh
        record['learned_reduction_percent'] = 100 * (1 - record['learned_ratio'] / record['uniform_ratio'])
        summary.append(record)
    return (model, summary)


def plot(model, summary, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    budgets = np.array([x['N'] for x in summary])
    Vuni = float(model['Vuniform'])
    Vstar = float(model['Vstar'])
    plt.rcParams.update({
        'font.size': 10.5,
        'axes.labelsize': 11,
        'axes.titlesize': 11.5,
        'legend.fontsize': 9.5,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    # Horizontal targets first, to keep the method curves visually prominent.
    ax.axhline(1.0, linestyle='--', linewidth=1.5, color='0.25', label='Learned limit (1)')
    ax.axhline(
        Vuni / Vstar,
        linestyle=':',
        linewidth=1.6,
        color='0.45',
        label=f'Uniform limit ({Vuni / Vstar:.3f})',
    )
    for label, base, fmt in [('Learned GLS', 'learned', 'o-'), ('Uniform GLS', 'uniform', 's-')]:
        mu = np.array([x[f'{base}_ratio'] for x in summary])
        lo = np.array([x[f'{base}_ratio_ci_low'] for x in summary])
        hi = np.array([x[f'{base}_ratio_ci_high'] for x in summary])
        ax.errorbar(
            budgets,
            mu,
            yerr=[mu - lo, hi - mu],
            fmt=fmt,
            markersize=5,
            linewidth=1.7,
            capsize=2.5,
            elinewidth=1.05,
            label=label,
        )
    ax.set_xscale('log', base=2)
    ax.set_xticks(budgets, labels=[BUDGET_LABELS[int(n)] for n in budgets], rotation=30)
    ax.set_xlabel('Total shots $N$')
    ax.set_ylabel('$\\frac{N\\,\\widehat{\\mathrm{MSE}}(\\widehat E;E_*)}{V_*}$')
    ax.grid(axis='y', alpha=0.16)
    h, labs = ax.get_legend_handles_labels()
    order = [2, 3, 0, 1]
    ax.legend(
        [h[i] for i in order],
        [labs[i] for i in order],
        loc='upper right',
        frameon=False,
        ncol=2,
    )
    if summary[0]['trials'] != SMOKE_REPS:
        ax.set_ylim(0.93, max(2.16, ax.get_ylim()[1]))
    fig.subplots_adjust(left=0.14, bottom=0.16, right=0.98, top=0.97)
    fig.savefig(outdir / 'learned_allocation_convergence.pdf', bbox_inches='tight')
    fig.savefig(outdir / 'learned_allocation_convergence.png', dpi=190, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    ax.axhline(1.0, linestyle='--', linewidth=1.5, color='0.35', label='Minimum (1)')
    for label, base, fmt in [
        ('Exact GLS weights', 'exact', 'o-'),
        ('Pilot GLS weights', 'pilot', 's-'),
    ]:
        mu = np.array([x[f'{base}_variance_ratio'] for x in summary])
        lo = np.array([x[f'{base}_variance_ratio_ci_low'] for x in summary])
        hi = np.array([x[f'{base}_variance_ratio_ci_high'] for x in summary])
        ax.errorbar(
            budgets,
            mu,
            yerr=[mu - lo, hi - mu],
            fmt=fmt,
            linewidth=1.65,
            markersize=5,
            capsize=2.3,
            elinewidth=0.9,
            label=label,
        )
    ax.set_xscale('log', base=2)
    ax.set_xticks(budgets, labels=[BUDGET_LABELS[int(n)] for n in budgets], rotation=30)
    ax.set_xlabel('Total shots $N$')
    ax.set_ylabel('$\\frac{n\\,\\mathrm{Var}(L\\mid\\mathrm{pilot})}{V_*}$')
    ax.grid(axis='y', alpha=0.16)
    h, labs = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ax.legend(
        [h[i] for i in order],
        [labs[i] for i in order],
        loc='upper right',
        frameon=False,
        ncol=1,
    )
    if summary[0]['trials'] != SMOKE_REPS:
        ax.set_ylim(0.97, max(1.66, ax.get_ylim()[1]))
    fig.subplots_adjust(left=0.14, bottom=0.16, right=0.98, top=0.97)
    fig.savefig(outdir / 'allocation_learning_diagnostic.pdf', bbox_inches='tight')
    fig.savefig(outdir / 'allocation_learning_diagnostic.png', dpi=190, bbox_inches='tight')
    plt.close(fig)


def analyze(data, figures, summaries, smoke):
    model, rows = summarize(data / 'trial_results.csv', data / 'model_validation.json', smoke)
    with (summaries / 'allocation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(model, rows, figures)
