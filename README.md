# Real-time quantum Krylov diagonalization

This repository contains the code for the numerical experiments reported in
Section 6 of [arXiv:2611.30746](https://arxiv.org/abs/2611.30746).

The simulations compare shot allocation and spectral reconstruction methods
at a fixed measurement budget. We measure the mean squared error (MSE)
relative to the lowest Ritz energy $E_{\ast}$ in the chosen Krylov subspace.

Given a Hamiltonian $H$, an initial state $|\psi_0\rangle$, a time step
$\tau$ and a Krylov dimension $m$, we define

```math
\mathcal{K}_m = \mathrm{span}\left\{
e^{-ij\tau H}|\psi_0\rangle : j=0,\ldots,m-1
\right\},
```

and the corresponding lowest Ritz energy

```math
E_{\ast} = \min_{0\neq v\in\mathcal{K}_m}
\frac{\langle v|H|v\rangle}{\langle v|v\rangle}.
```

Using $E_{\ast}$ as the target separates measurement error from the error
of approximating the ground-state energy in a finite-dimensional subspace.
The simulations sample measurement outcomes classically from exact
real-time evolution.

## Installation and verification

The code requires Python 3.12. From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Numerical experiments

| Paper | Experiment | Model | $m$ | Budgets | Trials per budget and case |
| --- | --- | --- | ---: | ---: | ---: |
| Figs. 3–4 | [Shot allocation](krylov/allocation.py) | Four-spin XYZ, product state | 3 | 9 | 1,000 or 2,000 |
| Fig. 5 | [Spectral reconstruction](krylov/reconstruction.py) | Four-spin XYZ, two occupied energies | 2 | 10 | 5,000 |
| Fig. 6 | [Comparison](krylov/comparison.py) | XYZ and Hubbard, seven cases | 3 or 4 | 3 | 1,000 |

To run all three experiments,

```sh
python run_experiments.py --workers 4
```

The full run generates 83,000 Monte Carlo trials, verifies the measurement
records and saves Figures 3–6 to `runs/paper/figures/` and the numerical
summaries to `runs/paper/summaries/`.

To run an individual experiment,

```sh
python run_experiments.py --experiment allocation
python run_experiments.py --experiment reconstruction
python run_experiments.py --experiment comparison
```

To check the complete workflow with five trials per case and budget,

```sh
python run_experiments.py --smoke
```

The smoke test writes its outputs to `runs/smoke/`. Each simulation
requires a fresh experiment directory. Use the `--output` option to
specify a different output directory.

Shot budgets, trial counts and random seeds are defined in
[protocol.py](krylov/protocol.py).
