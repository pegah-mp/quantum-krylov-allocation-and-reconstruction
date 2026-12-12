# Reproducing Figures 3–6

Use the [installation instructions](../README.md) and run all commands from the repository
root. In Windows PowerShell, the activation command is `.\.venv\Scripts\Activate.ps1`.

## Figure 5 from saved estimates

```sh
python preview.py
```

[The archive](../data/figure5/) has one directory per nominal budget.
Each row of `trials_<n>.csv` contains a pair of energy estimates (`raw`, `spectral`),
their common Ritz target (`target`) and solver diagnostics. The two estimates use
the same shot outcomes. The file `geometry.json` records the model parameters and
predicted limits. The file `audit.json` records the numerical checks on the fit.

[preview.py](../preview.py) recomputes the statistics from all 50,000 pairs,
compares the result with [summary.csv](../data/figure5/summary.csv) and checks the
predictions against the four-spin model. It writes `reconstruction.csv` and
`controlled_reconstruction_extended.{pdf,png}` to `runs/figure5/`.
This calculation starts from reported energies. To repeat the sampling and
spectral fits, use the reconstruction command below.

## Simulation

The following commands are independent. Run the line for the figure of interest.

```sh
python run_experiments.py --experiment allocation     --output runs/allocation
python run_experiments.py --experiment reconstruction --output runs/reconstruction
python run_experiments.py --experiment comparison     --output runs/comparison
```

Each command simulates the trials, verifies the records and computes the summaries.
For all three experiments in one directory, use `python run_experiments.py --workers 4`.
The default output is `runs/paper/`. The shorter `python run_experiments.py --smoke`
writes to `runs/smoke/`. Its 200 trials exercise all 40 case–budget combinations.
Use the full trial counts for statistical comparisons.

| Figure | File in `figures/` (PDF and PNG) | Table in `summaries/` |
| --- | --- | --- |
| 3 | `learned_allocation_convergence` | `allocation.csv` |
| 4 | `allocation_learning_diagnostic` | `allocation.csv` |
| 5 | `controlled_reconstruction_extended` | `reconstruction.csv` |
| 6 | `budget_curves` | `comparison.csv` |

Simulation requires a fresh experiment directory. To check or replot an existing
run, retain its `--output`, `--experiment` and `--smoke` options. For example, after
the comparison command above, the following commands check the saved records
and then add paired bootstrap intervals under `summaries/paired_bootstrap/`.

```sh
python run_experiments.py --experiment comparison --output runs/comparison --stage verify
python run_experiments.py --experiment comparison --output runs/comparison --stage analyze --bootstrap
```

## Measurement protocols

### Figures 3 and 4 · Shot allocation

The four-spin product state uses 65 settings, $m=3$ and $\tau=6$. The total budget
$N$ doubles from 80,000 to 20,480,000. There are 1,000 paired trials at each of the
first six budgets and 2,000 at each of the last three.

[The allocation routine](../krylov/allocation.py) uses a balanced pilot to
estimate the covariances and energy gradient. If the pilot fails the stability
checks or the allocation solver misses its tolerance, the remaining shots are
allocated uniformly. Both policies share the pilot. At each setting, they also
share the smaller of the two production counts and sample any excess separately.

Figure 3 includes the pilot in the cost of estimating the energy. Figure 4
evaluates the variance of the linearized energy error using only the production
count. It holds the pilot-selected counts fixed while comparing exact and
pilot-estimated GLS weights.

### Figure 5 · Spectral reconstruction

The four-spin reference state has weights 0.6 and 0.4 on two energies, with
$m=2$ and $\tau=2.5$. There is no pilot. Each of 39 settings receives
$\lfloor N/39\rfloor$ shots, giving $n=39\lfloor N/39\rfloor$ actual shots.
The ten nominal budgets run from 10,000 to 10,000,000.

[The reconstruction routine](../krylov/reconstruction.py) adds $10^{-8}I$ to
each exact single-shot covariance for the GLS fit. It uses the resulting
moment estimator's true covariance to weight the spectral fit. Starting with
401 grid points, the solver optimizes both energies and weights on
$[-0.7,0.4]$. All trials enter the MSE, including those with solver flags.

[The analysis](../krylov/reconstruction_figure.py) computes the standard error
of the mean of the scaled squared errors, $n(\widehat E-E_*)^2$. The plotted
intervals use Student's $t$ quantiles with a Bonferroni correction for 20 means.
The numerical audit of the fit is reported separately in the table.

### Figure 6 · Comparison across models

At each of 80,000, 320,000 and 1,280,000 shots, the [comparison](../krylov/comparison.py)
uses 1,000 trials per case. The time steps below apply to the normalized Hamiltonians.

| System | Reference state | Krylov dimension | Time step |
| --- | --- | --- | ---: |
| Three-site Hubbard | Sparse | 3, 4 | 4.9088 |
| Three-site Hubbard | Dense | 4 | 4.9088 |
| Four-spin XYZ | Sparse, dense | 4 | 7.66734 |
| Six-spin XYZ | Sparse | 3, 4 | 15.3207 |

The four GLS estimates share a balanced pilot costing 20% of the total budget.
The allocation policy mixes 16% uniform allocation into each of up to 22 updates.
Uniform and learned production use independent streams when the counts differ.
Within each allocation, the raw and reconstructed estimators use the same data.
Reconstruction uses a fixed grid of 3,201 energies on $[-1,1]$ and a covariance
estimate from the pilot.

| Trial column | Energy estimate |
| --- | --- |
| `u_raw` | Uniform production, GLS |
| `a_raw` | Learned production, GLS |
| `u_sp` | Spectral fit to uniform GLS moments |
| `a_sp` | Spectral fit to learned GLS moments |
| `full_uniform_direct` | Direct pooling of the pilot and uniform production shots |

The optional [bootstrap](../krylov/comparison_intervals.py) resamples whole
trial rows within each case and budget, preserving the pairing of all five estimates.

## Random streams and reference states

Each simulation writes `run.json` in its experiment directory. It records the
profile, seed, trial counts and package versions. [protocol.py](../krylov/protocol.py)
fixes the budgets and case order. Worker scheduling does not change the seeds.

| Experiment | NumPy seed sequence |
| --- | --- |
| Allocation | `[20261117, N, trial]` |
| Reconstruction | `[2026111701, N]` |
| Comparison | `[2026102707, case_id, N, trial, stream]` |

Comparison streams 0, 1 and 2 correspond to the pilot, uniform production
and learned production. [models.py](../krylov/models.py) uses the saved
[eigenbases](../reference_models/) to fix phases and the choice of eigenvectors
in degenerate subspaces. The filenames `xxz4` and `xxz6` refer to the XYZ chains.
Floating-point solver results can vary across numerical library builds.

## Validation history

The original code release reports verification and analysis of all 83,000 saved
trials with Python 3.12.16 and the pinned dependencies. It also reports agreement
with the first five archived trials in each of the 40 case–budget combinations
when rerunning the simulations. The present archive includes the energy records
for Figure 5 only. The [automated checks](../.github/workflows/checks.yml) run
the deterministic tests and the Figure 5 reanalysis.
