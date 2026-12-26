"""Read calibrated flux and its fractional covariance from one text table."""
import argparse
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parent / "data" / "spectra"


def load_spectrum(stem, directory=DIRECTORY):
    """Row i gives one bin. Columns k0, k1, ... are row i of the covariance."""
    x = np.loadtxt(Path(directory) / (stem + ".csv"), delimiter=",", skiprows=1, ndmin=2)
    k = x[:, 5:]
    if k.shape != (len(x), len(x)) or not np.allclose(k, k.T):
        raise ValueError("Missing or asymmetric continuum covariance")
    if not np.isfinite(x).all() or np.any(x[:, 3] <= 0) or np.any(x[:, 4] != x[0, 4]):
        raise ValueError("Invalid flux, errors or instrumental dispersion")
    return dict(
        line=x[:, 0].astype(int),
        v=x[:, 1],
        flux=x[:, 2],
        err=x[:, 3],
        lsf_sigma=x[0, 4],
        cont_cov=k,
    )


def convert(source, output):
    """Export the likelihood inputs from a calibrate.py or excited.py archive."""
    with np.load(source) as z:
        n = len(z["v"])
        x = np.column_stack(
            (z["line"], z["v"], z["flux"], z["err"], np.full(n, z["lsf_sigma"]), z["cont_cov"])
        )
        header = "line,v,flux,err,lsf_sigma," + ",".join(f"k{i}" for i in range(n))
        np.savetxt(
            output / (source.stem + ".csv"),
            x,
            fmt="%.17g",
            header=header,
            comments="",
            delimiter=",",
        )
        for key, value in load_spectrum(source.stem, output).items():
            np.testing.assert_array_equal(value, z[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.files:
        convert(f, args.out)
