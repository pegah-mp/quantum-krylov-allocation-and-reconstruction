"""Budgets, trial counts and random seeds for the three experiments."""

SMOKE_REPS = 5

ALLOCATION_SEED = 20261117
ALLOCATION_BUDGETS = tuple(80_000 * 2**k for k in range(9))


def allocation_repetitions(budget: int) -> int:
    """The three largest allocation budgets have twice as many Monte Carlo trials."""
    return 2_000 if budget >= 5_120_000 else 1_000


RECONSTRUCTION_SEED = 2026111701
RECONSTRUCTION_REPS = 5_000
RECONSTRUCTION_BUDGETS = (
    10_000, 20_000, 46_000, 100_000, 215_000, 464_000, 1_000_000,
    2_150_000, 4_640_000, 10_000_000,
)

COMPARISON_SEED = 2026102707
BOOTSTRAP_SEED = 2026102708
COMPARISON_REPS = 1_000
COMPARISON_BUDGETS = (80_000, 320_000, 1_280_000)
# Case order is part of the random-seed specification.
COMPARISON_CASES = (
    ("hubbard3_sparse", 3), ("hubbard3_sparse", 4), ("hubbard3_dense", 4),
    ("xxz4_sparse", 4), ("xxz4_dense", 4), ("xxz6_sparse", 3), ("xxz6_sparse", 4),
)
