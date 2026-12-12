# Real-time quantum Krylov diagonalization

This repository contains the code for the numerical experiments reported in
Section 6 of [arXiv:2611.30746](https://arxiv.org/abs/2611.30746).

The simulations compare ways of allocating circuit shots and reconstructing
spectral moments at a fixed measurement budget. We measure the mean squared
error (MSE) relative to the lowest Ritz energy $E_*$ in the chosen Krylov
subspace. Given a Hamiltonian $H$, initial state $|\psi_0\rangle$, time step
$\tau$ and Krylov dimension $m$, we use

$$
\mathcal K_m = \operatorname{span}\{e^{-ij\tau H}|\psi_0\rangle : j=0,\ldots,m-1\},
\qquad
E_* = \min_{0\ne v\in\mathcal K_m}
\frac{\langle v|H|v\rangle}{\langle v|v\rangle}.
$$

Using $E_*$ as the target separates measurement error from the error of
approximating the ground energy in a finite subspace. The code samples
measurement outcomes classically from exact time evolution.

## Installation and verification

Run these commands from the repository root with Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Numerical experiments

| Paper | Experiment | Model | $m$ | Budgets | Trials per budget and case |
| --- | --- | --- | ---: | ---: | ---: |
| Figs. 3–4 | [Allocation](krylov/allocation.py) | Four-spin XYZ, product state | 3 | 9 | 1,000 or 2,000 |
| Fig. 5 | [Reconstruction](krylov/reconstruction.py) | Four-spin XYZ, two occupied energies | 2 | 10 | 5,000 |
| Fig. 6 | [Comparison](krylov/comparison.py) | XYZ and Hubbard, seven cases | 3 or 4 | 3 | 1,000 |

```sh
python run_experiments.py --workers 4
```

The full run generates 83,000 trials, verifies the records and writes Figures
3–6 to `runs/paper/figures/` and tables to `runs/paper/summaries/`.
Use `--smoke` for a workflow check with five trials per case and budget.
The [reproduction guide](docs/reproduction.md) gives the individual commands,
shot budgets, pairing conventions and output columns.
