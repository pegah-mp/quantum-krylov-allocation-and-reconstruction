"""Compute all 105 manuscript MSE values and draw the seven-panel comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .comparison import CASES, BUDGETS
from .protocol import SMOKE_REPS, COMPARISON_REPS

METHODS = [
    ('u_raw', 'Uniform / raw', '#4c78a8', 'o', '-'),
    ('a_raw', 'Learned / raw', '#b279a2', 's', '-'),
    ('u_sp', 'Uniform / reconstruction', '#59a14f', '^', '--'),
    ('a_sp', 'Learned / reconstruction', '#e15759', 'D', '--'),
    ('full_uniform_direct', 'Uniform / all shots', '#555555', 'x', ':'),
]


def analyze(trials: Path, figures: Path, summaries: Path, smoke: bool) -> None:
    """Use trial energies directly; no numerical values are hard-coded."""
    reps = SMOKE_REPS if smoke else COMPARISON_REPS
    rows = []
    for case, m in CASES:
        for N in BUDGETS:
            frame = pd.read_csv(trials / f'{case}_m{m}_N{N}.csv')
            if len(frame) != reps:
                raise ValueError(
                    f'{case}, m={m}, N={N}: expected {reps} trials, found {len(frame)}',
                )
            matches_case = frame.case.eq(case).all() and frame.m.eq(m).all()
            matches_budget = frame.N.eq(N).all() and (frame.Np + frame.n).eq(N).all()
            if not (matches_case and matches_budget and np.array_equal(frame.rep, np.arange(reps))):
                raise ValueError(f'Incorrect case, trial indices or shot counts for {case} at {N}')
            for key, *_ in METHODS:
                losses = (frame[key].to_numpy() - frame.target.to_numpy()) ** 2
                if not np.isfinite(losses).all():
                    raise ValueError(f'Nonfinite reports in {case}, {N}, {key}.')
                rows.append(dict(case=case, m=m, N=N, method=key, mse=losses.mean()))
    data = pd.DataFrame(rows)
    data.to_csv(summaries / 'comparison.csv', index=False)
    plt.rcParams.update({
        'font.size': 9,
        'pdf.fonttype': 42,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.4), layout='constrained')
    for ax, (case, m) in zip(axes.flat, CASES):
        part = data[(data.case == case) & (data.m == m)]
        for key, label, color, marker, style in METHODS:
            series = part[part.method == key].sort_values('N')
            ax.plot(
                series.N,
                series.mse,
                label=label,
                color=color,
                marker=marker,
                ls=style,
                markersize=4,
            )
        title = case.replace('hubbard3', 'Hubbard').replace('xxz', 'Spin-').replace('_', ' ')
        ax.set(
            title=f'{title}, m={m}',
            xscale='log',
            yscale='log',
            xlabel='Total shots',
            ylabel='Energy MSE',
        )
        ax.grid(alpha=0.18, which='major')
    axes.flat[-1].axis('off')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc='center', frameon=False, fontsize=9)
    fig.savefig(figures / 'budget_curves.pdf', bbox_inches='tight')
    fig.savefig(figures / 'budget_curves.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
