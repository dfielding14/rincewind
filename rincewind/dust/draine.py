"""Offline optics for spherical grains from B. T. Draine's Princeton tables."""

import gzip
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .optics import DENSITY, Optics, _HC


def _read(path, material):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = [line.strip() for line in stream if line.strip()]
    if len(lines) < 5 or not lines[1].startswith(material):
        raise ValueError(f"Expected {material} in {path}")
    na, nw = (int(line.split()[0]) for line in lines[3:5])
    if min(na, nw) < 2 or len(lines) != 5 + na * (nw + 2):
        raise ValueError(f"Invalid block count in {path}")
    radius, blocks = [], []
    for i in range(5, len(lines), nw + 2):
        if ("radius(micron)" not in lines[i]
                or lines[i+1].split() != ["w(micron)", "Q_abs", "Q_sca", "g=<cos>"]):
            raise ValueError(f"Invalid column or radius header in {path}")
        radius.append(float(lines[i].split()[0]))
        blocks.append(np.loadtxt(lines[i+2:i+2+nw]))
    a = np.array(radius) * 1.e-4
    wave, qa, qs, g = np.moveaxis(blocks, -1, 0)
    if (not np.isfinite(blocks).all() or not np.isfinite(a).all()
            or np.any(a <= 0) or np.any(np.diff(a) <= 0)
            or np.any(wave != wave[0]) or np.any(wave <= 0) or np.any(np.diff(wave[0]) >= 0)
            or np.any(qa <= 0) or np.any(qs <= 0) or np.any(np.abs(g) > 1)):
        raise ValueError(f"Invalid grid or optical efficiencies in {path}")
    return a, _HC / (wave[0] * 1.e-4), np.stack((np.log(qa), np.log(qs), 1-g), axis=-1)


def optics_table(directory, photon, *, size=None, density=DENSITY):
    """Sample Gra_81.gz and suvSil_81.gz at group energies in erg.

    Return absorption, scattering and transport scattering in cm²/g of each
    material, indexed by radius, material (graphite, silicate), and group.
    Use the native radii or supply an increasing grid in cm. Densities are
    in g/cm³. Interpolate log Q_abs, log Q_sca and 1-g bilinearly in log
    radius and log energy, without extrapolation. See docs/dust-tables.md.
    """
    directory = Path(directory)
    a, energy, graphite = _read(directory / "Gra_81.gz", "Graphite")
    b, other, silicate = _read(directory / "suvSil_81.gz", "Astronomical silicate, smoothed UV")
    if not np.array_equal(a, b) or not np.array_equal(energy, other):
        raise ValueError("Graphite and silicate tables must share both grids")

    photon = np.atleast_1d(np.asarray(photon, float))
    size = a if size is None else np.atleast_1d(np.asarray(size, float))
    density = np.asarray(density, float)
    if (density.shape != (2,) or photon.ndim != 1 or not photon.size
            or size.ndim != 1 or not size.size or np.any(np.diff(size) <= 0)
            or any(not np.all(np.isfinite(x) & (x > 0)) for x in (density, photon, size))):
        raise ValueError("Need two densities, positive group energies and increasing radii")

    table = RegularGridInterpolator((np.log(a), np.log(energy)),
                                    np.stack((graphite, silicate), axis=2))
    q = table((np.log(size)[:, None], np.log(photon)[None, :])).swapaxes(1, 2)
    area = 0.75 / (size[:, None, None] * density[None, :, None])
    absorption = area * np.exp(q[..., 0])
    scattering = area * np.exp(q[..., 1])
    return Optics(size, absorption, scattering, scattering * q[..., 2])
