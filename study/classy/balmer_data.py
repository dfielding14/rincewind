"""Fold the ESO slit spectrum of J1416+1223 and cancel the [N II] doublet.

To rebuild the small input table, run this module with the two VIS FITS files
in the order 1D, 2D. Only that step requires Astropy. See BALMER.md.
"""
from pathlib import Path

import numpy as np

C = 299792.458
W0 = 6562.801 * (1 + 0.1231556) * np.exp(-5.9 / C)  # air, Angstrom
SHIFT = C * np.log(6583.45 / 6548.05)
RATIO = 2.96
EDGES = np.array([0.0, 35.0, 70.0, 110.0, 150.0, 190.0, 240.0, 300.0, 370.0, 450.0, 540.0])
BASE = np.array([2200.0, 2550.0])
TABLE = Path(__file__).parent / "data" / "balmer_j1416.csv"


def extract(vis1d, vis2d, output=TABLE):
    """Save the sum of 21 rows and its 7-row subset in 1e-16 cgs per Å."""
    from astropy.io import fits

    with fits.open(vis1d) as h:
        t = h[1].data[0]
        wave = 10.0 * t["WAVE"]
        keep = np.abs(C * np.log(wave / W0)) < 2600.0
        wave = wave[keep]
        response = 1e16 * t["FLUX"][keep] / t["FLUX_REDUCED"][keep]
    with fits.open(vis2d) as h:
        hdr = h[0].header
        x = np.flatnonzero(keep) + 1 - hdr["CRPIX1"]
        np.testing.assert_allclose(wave, 10 * (hdr["CRVAL1"] + x * hdr["CDELT1"]))
        np.testing.assert_allclose(hdr["CDELT2"], 0.16)
        counts, errors, flags = [np.asarray(k.data[36:57, keep], float) for k in h]
        if np.any(flags) or np.any(errors <= 0) or not np.isfinite(response).all():
            raise ValueError("Check the flags and calibration before extracting these rows")
    columns = [wave]
    for rows in [slice(0, 21), slice(7, 14)]:
        columns += [response * counts[rows].sum(0), response * np.linalg.norm(errors[rows], axis=0)]
    np.savetxt(
        output,
        np.column_stack(columns),
        fmt="%.10g",
        delimiter=",",
        header="wave_A,flux,err,central_flux,central_err",
        comments="",
    )


def weights(wave, edges):
    """Widths in Å of the overlaps between pixels and signed velocity bins."""
    bounds = W0 * np.exp(edges[:, None] / C)
    return np.diff(np.clip(bounds - wave, -0.1, 0.1), axis=0)


def measure(central=False, table=TABLE):
    """Return integrated blue/red fluxes, pixel covariance and baseline response.

    At velocity u the contaminants have copies at u+SHIFT and u-SHIFT.
    Subtract both with their known relative strengths. Remove a straight
    continuum estimated from two remote windows. Every operation is linear,
    so shared continuum pixels and partial edge pixels propagate together.
    """
    wave, full, err, small, small_err = np.loadtxt(table, delimiter=",", skiprows=1).T
    y, s = (small, small_err) if central else (full, err)
    w = []
    for sign in [-1, 1]:
        v = sign * EDGES
        band = weights(wave, v)
        band -= weights(wave, v + SHIFT) / RATIO + RATIO * weights(wave, v - SHIFT)
        w.append(sign * band)
    w = np.array(w)

    # Each row of sky integrates one continuum window. Fit a line exactly
    # through their two means. Subtract its integral through the same filter.
    sky = np.vstack([weights(wave, -BASE[::-1]), weights(wave, BASE)])
    line = np.column_stack([np.ones_like(wave), wave - W0])
    matrix = np.linalg.inv(sky @ line)
    coeff = (w @ line) @ matrix
    bw = w - coeff @ sky
    noise = bw.sum(0) * s
    baseline = matrix @ (sky @ y)
    return dict(
        sides=bw @ y,
        pixel_cov=noise @ noise.T,
        baseline=baseline[0],
        offset=w.sum(axis=(0, 2)),
        # Symmetric Hα contributes half its paired flux to each remote window.
        base_response=-0.5 * coeff.sum(axis=(0, 2)),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vis1d")
    p.add_argument("vis2d")
    p.add_argument("--out", default=TABLE)
    args = p.parse_args()
    extract(args.vis1d, args.vis2d, args.out)
