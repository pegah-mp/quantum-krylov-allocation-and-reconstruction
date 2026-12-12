"""Deterministic checks. No Monte Carlo trials are needed."""
import unittest

import numpy as np

from krylov import allocation, protocol as p, reconstruction as rec


class Numerics(unittest.TestCase):
    def test_allocation_derivatives_and_probabilities(self):
        allocation.verify_model()

    def test_budget_accounting(self):
        for n in p.ALLOCATION_BUDGETS:
            pilot = allocation.pilot_counts(n)
            self.assertGreaterEqual(pilot.min(), 1)
            self.assertLessEqual(pilot.sum(), n // 2)
            weights = np.arange(1, len(pilot) + 1)
            counts = allocation.largest_remainder(weights / weights.sum(), n - pilot.sum())
            self.assertEqual((pilot + counts).sum(), n)

    def test_prediction(self):
        ex, _, covariance, gradient, _, pred = rec.setup()
        self.assertEqual(ex.Q, 39)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(), 0)
        self.assertAlmostEqual(rec.report_energy(ex.zstar), ex.trueE, places=10)
        self.assertAlmostEqual(gradient @ covariance @ gradient, 5.382033578, places=7)
        self.assertAlmostEqual(pred["gain"], 2.472212230, places=7)
        self.assertAlmostEqual(pred["fraction"], 0.459345375, places=7)

    def test_documented_trial_counts(self):
        self.assertEqual(sum(map(p.allocation_repetitions, p.ALLOCATION_BUDGETS)), 12000)
        self.assertEqual(len(p.RECONSTRUCTION_BUDGETS) * p.RECONSTRUCTION_REPS, 50000)
        cells = len(p.COMPARISON_CASES) * len(p.COMPARISON_BUDGETS)
        self.assertEqual(cells * p.COMPARISON_REPS, 21000)
        self.assertEqual((len(p.ALLOCATION_BUDGETS) + len(p.RECONSTRUCTION_BUDGETS)
                          + cells) * p.SMOKE_REPS, 200)
