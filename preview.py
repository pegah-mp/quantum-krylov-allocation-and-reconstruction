"""Reproduce Figure 5 from paired energy estimates archived with the paper."""

import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import pandas as pd

from krylov.reconstruction import setup

DATA = Path(__file__).resolve().parent / "data" / "figure5"
STEM = "controlled_reconstruction_extended"


def reproduce(output):
    """Check the model prediction and the plotted values against the archive."""
    matplotlib.use("Agg")
    from krylov.reconstruction_figure import analyze

    output.mkdir(parents=True, exist_ok=True)
    analyze(DATA, output, output, smoke=False)
    table = pd.read_csv(output / "reconstruction.csv")
    reference = pd.read_csv(DATA / "summary.csv")
    pd.testing.assert_frame_equal(table, reference, rtol=1e-10, atol=1e-12)

    prediction = setup()[-1]
    for column, value in [
        ("GLS_prediction", prediction["raw"]),
        ("Reconstructed_prediction", prediction["raw"] - prediction["gain"]),
    ]:
        np.testing.assert_allclose(table[column], value, rtol=1e-10, atol=1e-12)
    return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Also save a copy of Figure 5 at this PNG path")
    args = parser.parse_args()
    directory = Path("runs/figure5")
    pred = reproduce(directory)
    if args.plot and args.plot.resolve() != (directory / f"{STEM}.png").resolve():
        copyfile(directory / f"{STEM}.png", args.plot)
    print("Predicted limits of n × MSE for Figure 5")
    print(f"GLS              {pred['raw']:.6f}")
    print(f"Reconstructed    {pred['raw'] - pred['gain']:.6f}")
    print(f"Figure and summary table written to {directory}/")
