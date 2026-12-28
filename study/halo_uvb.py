"""Incident isotropic UV/X-ray backgrounds for a spherical halo.

Keep the authors' data together in one directory. See docs/halo-uvb.md for
sources, assumptions and the comparison to optically thin H and He rates.
"""

import hashlib
import io
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

PLANCK = 6.62607015e-27  # erg s
EV = 1.602176634e-12  # erg
RY = 13.60569312  # eV
HC = PLANCK * 2.99792458e18 / EV  # eV Angstrom
FG20 = "fg20_102720_rescaled.zip"
SHA256 = {
    FG20: "587a27854de50c95d79901b514d9acee421119ca41ff483eaeea84b6d695d49d",
    "UVB.out": "a708586ead551202c068b049d48afa87b96695c5a5d12253e9b9bbb74efd75dc",
    "photorates.out": "b831cc1537f86d24f2bcdf99fe7ea6a2ea239d761ee673d433e85c8d6756a06b",
}


def _read(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Unexpected checksum for {path}. See docs/halo-uvb.md.")
    return io.BytesIO(data)


def _model(model):
    name = model.upper()
    if name not in ("FG20", "FG20-SMOOTH", "HM12"):
        raise ValueError("Use FG20, FG20-smooth or HM12")
    return name


@lru_cache(maxsize=4)
def _tables(directory, fg):
    """Read J_nu(z,E) and separately tabulated H I, He I, He II rates."""
    if fg:
        with ZipFile(_read(directory / FG20)) as archive:
            with archive.open("fg20_spec_nu.dat") as f:
                z = np.fromstring(f.readline(), sep=" ")
                spec = np.loadtxt(f)
            rates = np.loadtxt(archive.open("fg20_treecool_thin.dat"))
        energy = RY * spec[:, 0]
        intensity = 1.e-21 * spec[:, 1:].T
        rates[:, 0] = 10**rates[:, 0] - 1.
    else:
        with _read(directory / "UVB.out") as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith(b"#"):
                    z = np.fromstring(line, sep=" ")
                    break
            spec = np.loadtxt(f)[::-1]  # Keep both sides of coincident wavelengths.
        energy = HC / spec[:, 0]
        intensity = spec[:, 1:].T
        rates = np.loadtxt(_read(directory / "photorates.out"))[:, [0, 1, 3, 5, 2, 4, 6]]
        rates[:, 4:] *= EV
    return z, energy, intensity, rates


def _at(z, grid, values):
    if np.ndim(z) or not grid[0] <= z <= grid[-1]:
        raise ValueError(f"Supply one redshift in [{grid[0]}, {grid[-1]}]")
    i = max(1, np.searchsorted(grid, z))
    w = (z - grid[i-1]) / (grid[i] - grid[i-1])
    return (1.-w)*values[i-1] + w*values[i]


def spectrum(redshift, model="FG20", directory="."):
    """Return energy [eV] and J_nu [erg cm⁻² s⁻¹ Hz⁻¹ sr⁻¹] at fixed z.

    Repeated energies encode the two sides of a spectral break. For FG20
    use left-constant intervals from 4 to 10 Ry to reproduce the published
    He II rates. Choose FG20-smooth to assess this interpolation choice.
    Both variants keep the break at the H I edge.
    """
    name = _model(model)
    fg = name != "HM12"
    z, energy, intensity, _ = _tables(Path(directory).resolve(), fg)
    energy = energy.copy()
    j = _at(redshift, z, intensity)
    if name == "FG20":
        i = np.flatnonzero((energy[:-1] >= 4*RY) & (energy[1:] <= 10*RY)) + 1
        energy = np.insert(energy, i, energy[i])
        j = np.insert(j, i, j[i-1])
    if fg:
        # Extend the last sample below and first above each break to the
        # threshold. In particular, nonionizing light cannot leak above 1 Ry.
        for edge in (13.60, 54.42):
            i = np.searchsorted(energy, edge)
            energy = np.insert(energy, i, [edge, edge])
            j = np.insert(j, i, j[[i-1, i]])
    return energy, j


def published(redshift, model="FG20", directory="."):
    """Return thin photoionization [s⁻¹] and heating [erg s⁻¹] per H I, He I, He II."""
    _, _, _, rates = _tables(Path(directory).resolve(), _model(model) != "HM12")
    row = _at(redshift, rates[:, 0], rates[:, 1:])
    return row[:3], row[3:]


def _panels(energy, intensity, edges):
    """Split at every spectral knot and group boundary, preserving jumps."""
    e, j, edges = (np.asarray(v, float) for v in (energy, intensity, edges))
    if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
            or edges[0] <= 0 or (np.diff(edges) <= 0).any()):
        raise ValueError("Need increasing positive finite edges in eV")
    if (e.ndim != 1 or e.size < 2 or not np.isfinite(e).all()
            or not 0 < e[0] < e[-1] or (np.diff(e) < 0).any()
            or j.shape != e.shape or not np.isfinite(j).all() or (j < 0).any()):
        raise ValueError("Need sorted positive energies and nonnegative intensities")
    knots = np.union1d(e, edges)
    knots = knots[(knots >= max(e[0], edges[0])) & (knots <= min(e[-1], edges[-1]))]
    a, b = knots[:-1], knots[1:]
    i = e.searchsorted(a, side="right") - 1
    width = np.log1p((b-a)/a)
    span = np.log1p((e[i+1]-e[i])/e[i])
    # Use a power law except when a sample is zero. There J is linear in ln E.
    log = (j[i] > 0) & (j[i+1] > 0)
    left, right = j[i].copy(), j[i+1].copy()
    left[log], right[log] = np.log(left[log]), np.log(right[log])
    f = np.log1p((a-e[i])/e[i]) / span
    start = (1.-f)*left + f*right
    change = (right-left) * (width/span)
    return a, width, start, change, log


def group(energy, intensity, edges):
    """Integrate J_nu/h over ln E in each group, in photons cm⁻² s⁻¹ sr⁻¹.

    Only the spectrum within its tabulated range contributes. The integral
    is analytic for each power law or linear segment.
    """
    a, width, start, change, log = _panels(energy, intensity, edges)
    mean = start + 0.5*change
    # (exp(y)-exp(x))/(y-x), evaluated stably even for a flat segment.
    delta = np.abs(change[log])
    factor = np.divide(-np.expm1(-delta), delta, out=np.ones_like(delta), where=delta > 0)
    mean[log] = np.exp(start[log] + np.maximum(0., change[log])) * factor
    index = np.searchsorted(edges, a, side="right") - 1
    return np.bincount(index, weights=width*mean/PLANCK, minlength=len(edges)-1)


def background(edges, redshift, model="FG20", directory="."):
    """Return per-steradian photon intensities for radhydro.Wind(background=...)."""
    return group(*spectrum(redshift, model, directory), edges)


def quadrature(energy, intensity, edges, order=8):
    """Return energies and photon intensities for integrating continuous rates.

    Supply all cross-section thresholds among the edges. Multiply the weights
    by 4 pi and the absorption cross sections and sum for isotropic rates.
    """
    a, width, start, change, log = _panels(energy, intensity, edges)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = (nodes+1.)*0.5
    e = a[:, None]*np.exp(width[:, None]*x)
    j = start[:, None] + change[:, None]*x
    j[log] = np.exp(j[log])
    photons = j * (width[:, None]*weights) / (2.*PLANCK)
    return e.ravel(), photons.ravel()


def compare(data, redshift, model, directory):
    """Compare grouped, continuous and published H/He rates per target ion."""
    from rincewind.radiation import atoms

    if not np.array_equal(data["Z"][:2], [1, 2]):
        raise ValueError("Expected hydrogen and helium first in the network")
    ions = [0, 2, 3]
    if np.any(data.get("sigma2", np.zeros_like(data["sigma"]))[ions]):
        raise ValueError("The H/He comparison assumes single photoionizations only")
    threshold = data["threshold"][ions, None]
    incident = spectrum(redshift, model, directory)
    edges = data["edges"]
    photons = group(*incident, edges)

    def rates(energy, intensity, cross, edge):
        absorbed = 4*np.pi*intensity*cross
        return absorbed.sum(axis=1), (absorbed*(energy-edge)*EV).sum(axis=1)

    def continuous(lo, hi):
        cuts = np.unique(np.clip(np.r_[lo, atoms.THRESHOLD, hi], lo, hi))
        energy, intensity = quadrature(*incident, cuts)
        return rates(energy, intensity, atoms.cross_sections(energy), atoms.THRESHOLD[:, None])

    # Verner fits are defined up to 50 keV. Separate the loss of the
    # high-energy tail from the error of representing each band by one energy.
    result = dict(published=published(redshift, model, directory),
                  continuous=continuous(atoms.THRESHOLD[0], 5.e4),
                  in_band=continuous(edges[0], edges[-1]),
                  grouped=rates(data["energy"], photons, data["sigma"][ions], threshold))
    rows = []
    for i, ion in enumerate(("HI", "HeI", "HeII")):
        row = dict(model=model, redshift=redshift, ion=ion)
        for label, (gamma, heat) in result.items():
            row["gamma_"+label] = gamma[i]
            row["heat_"+label] = heat[i]
        rows.append(row)
    return rows


def main():
    import argparse
    import csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="Atomic table NPZ with group edges in eV")
    parser.add_argument("directory", type=Path, help="Directory of the authors' input files")
    parser.add_argument("--out", type=Path, help="Output directory (default is the input directory)")
    parser.add_argument("--redshift", nargs="+", type=float, default=[0., 1., 2., 3.])
    parser.add_argument("--models", nargs="+", default=["FG20", "HM12", "FG20-smooth"])
    args = parser.parse_args()
    out = args.out or args.directory
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        with np.load(args.table) as table:
            light = []
            for z in args.redshift:
                light.append(background(table["edges"], z, model, args.directory))
                rows.extend(compare(table, z, model, args.directory))
            np.savez_compressed(out / (model.lower()+".npz"), model=model, redshift=args.redshift,
                                edges=table["edges"], energy=table["energy"], background=light)
    with (out / "rates.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
