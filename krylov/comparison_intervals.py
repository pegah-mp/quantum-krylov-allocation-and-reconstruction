"""Paired-bootstrap contrasts for the seven-case comparison."""

import json

import numpy as np
import pandas as pd

from .protocol import COMPARISON_CASES as CASES, COMPARISON_BUDGETS as BUDGETS, BOOTSTRAP_SEED

METHODS = ['u_raw', 'a_raw', 'u_sp', 'a_sp', 'full_uniform_direct']
CONTRASTS = {
    'allocation_raw': ('u_raw', 'a_raw'),
    'reconstruction_uniform': ('u_raw', 'u_sp'),
    'reconstruction_learned': ('a_raw', 'a_sp'),
    'combined': ('u_raw', 'a_sp'),
    'allocation_after_projection': ('u_sp', 'a_sp'),
    'versus_full_uniform': ('full_uniform_direct', 'a_sp'),
    'full_uniform_vs_pilot_uniform': ('u_raw', 'full_uniform_direct'),
}


def paired_contrasts(trials, outdir, repetitions):
    """Resample whole trial rows so all five methods preserve their pairing."""
    outdir.mkdir(exist_ok=True, parents=True)
    files = [trials / f'{case}_m{m}_N{N}.csv' for case, m in CASES for N in BUDGETS]
    summaries = []
    ct = []
    for path in sorted(files):
        df = pd.read_csv(path)
        if len(df) != repetitions:
            raise ValueError(f'Wrong trial count in {path}')
        loss = np.column_stack([(df[k] - df.target).to_numpy() ** 2 for k in METHODS])
        mean = loss.mean(axis=0)
        n = len(df)
        rng = np.random.default_rng(
            np.random.SeedSequence([
                BOOTSTRAP_SEED,
                CASES.index((df.case.iloc[0], int(df.m.iloc[0]))),
                int(df.N.iloc[0]),
            ]),
        )
        boot = []
        for _ in range(25):
            ix = rng.integers(n, size=(2000, n))
            boot.append(loss[ix].mean(axis=1))
        boot = np.concatenate(boot)
        base = dict(
            case=df.case.iloc[0],
            m=int(df.m.iloc[0]),
            N=int(df.N.iloc[0]),
            reps=n,
            target=float(df.target.iloc[0]),
            mse=dict(zip(METHODS, map(float, mean))),
            failures={k: int(df[k + '_failed'].sum()) for k in METHODS},
            negatives={k: int(df[k + '_negative'].sum()) for k in METHODS},
            clipped={k: int(df[k + '_clipped'].sum()) for k in METHODS},
            pilot_unstable=int((1 - df.pilot_stable).sum()),
            same_allocations=int(df.allocations_equal.sum()),
            maxgap=float(max(df.u_gap.max(), df.a_gap.max())),
            exceptions=int(df.u_solver_exception.sum() + df.a_solver_exception.sum()),
            cov_floors=int(df.u_cov_floor_active.sum() + df.a_cov_floor_active.sum()),
        )
        contrasts = {}
        for key, (a, b) in CONTRASTS.items():
            i = METHODS.index(a)
            j = METHODS.index(b)
            delta = boot[:, i] - boot[:, j]
            gain = 100 * (1 - boot[:, j] / boot[:, i])
            q = [0.025, 0.975]
            family_q = [0.05 / (2 * 21), 1 - 0.05 / (2 * 21)]
            value = dict(
                difference=float(mean[i] - mean[j]),
                difference_ci=np.quantile(delta, q).tolist(),
                gain_pct=float(100 * (1 - mean[j] / mean[i])),
                gain_ci=np.quantile(gain, q).tolist(),
            )
            if key == 'combined':
                value['familywise_difference_ci'] = np.quantile(delta, family_q).tolist()
                value['familywise_gain_ci'] = np.quantile(gain, family_q).tolist()
            contrasts[key] = value
            ct.append(
                dict(
                    case=base['case'],
                    m=base['m'],
                    N=base['N'],
                    contrast=key,
                    **{k: v for k, v in value.items() if not isinstance(v, list)},
                    difference_low=value['difference_ci'][0],
                    difference_high=value['difference_ci'][1],
                    gain_low=value['gain_ci'][0],
                    gain_high=value['gain_ci'][1],
                ),
            )
        interaction = boot[:, 1] - boot[:, 3] - (boot[:, 0] - boot[:, 2])
        base['interaction'] = dict(
            value=float(mean[1] - mean[3] - (mean[0] - mean[2])),
            ci=np.quantile(interaction, [0.025, 0.975]).tolist(),
        )
        base['contrasts'] = contrasts
        summaries.append(base)
    (outdir / 'summary.json').write_text(json.dumps(summaries, indent=2))
    pd.DataFrame(ct).to_csv(outdir / 'contrasts.csv', index=False)
    rows = []
    for x in summaries:
        rows.append(
            dict(
                case=x['case'],
                m=x['m'],
                N=x['N'],
                **x['mse'],
                **{k + '_failures': v for k, v in x['failures'].items()},
                **{k + '_negative': v for k, v in x['negatives'].items()},
                maxgap=x['maxgap'],
            ),
        )
    pd.DataFrame(rows).to_csv(outdir / 'mse_summary.csv', index=False)
    report = dict(
        total_pilots=len(summaries) * repetitions,
        production_arms=2 * len(summaries) * repetitions,
        solver_exceptions=sum((x['exceptions'] for x in summaries)),
        covariance_floors=sum((x['cov_floors'] for x in summaries)),
        max_solver_gap=max((x['maxgap'] for x in summaries)),
        combined_pointwise_positive=sum((x['contrasts']['combined']['difference_ci'][0] > 0 for x in summaries)),
        combined_familywise_positive=sum((x['contrasts']['combined']['familywise_difference_ci'][0] > 0 for x in summaries)),
        combined_point_estimate_better=sum((x['contrasts']['combined']['difference'] > 0 for x in summaries)),
        allocation_after_projection_positive=sum((x['contrasts']['allocation_after_projection']['difference_ci'][0] > 0 for x in summaries)),
        allocation_after_projection_negative=sum((x['contrasts']['allocation_after_projection']['difference_ci'][1] < 0 for x in summaries)),
    )
    (outdir / 'aggregate.json').write_text(json.dumps(report, indent=2))
