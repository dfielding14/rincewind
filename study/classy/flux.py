"""Binned COS flux forward model for pressure-balanced cloud spheres."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.special import ndtr

from .steady import HERE, cooling

# Xu et al. (2022), Table 1. The last wavelength matches the Rincewind
# 1526.707-Angstrom preset. All speed bins use the supplied data centers.
LINES = {
    1190: 0.277 * 1190.42,
    1193: 0.575 * 1193.29,
    1526: 0.133 * 1526.707,
    1265: 1.09 * 1264.73,
    1309: 0.080 * 1309.28,
}


@lru_cache
def backend():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "flux.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(HERE / "flux.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        func = ct.CDLL(str(lib)).predict_flux
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
    i, d = ct.c_int, ct.c_double
    func.argtypes = [vec, vec, vec, i, i, vec, vec, i, d, d, d, d, i, i, i, i, vec, ints, vec, vec]
    func.restype = None
    return func


class Flux:
    """Predict transmissions for signed velocity bin centers (km/s).

    Coordinates are log10 hot and cool loadings, log10 reference cloud mass
    in solar masses, Gaussian cloud dispersion (km/s), log10 scale alpha and
    log10 fraction of silicon in Si II (depletion included). Launch mass
    is reference mass times alpha**3. Drag and turbulent coefficients are
    their reference values times alpha. b is the total internal Doppler b.
    """

    def __init__(
        self,
        wind,
        v,
        line,
        *,
        b=20.0,
        sigma_inst=20.0,
        dv=4.0,
        bin_width=40.0,
        grouping=0.0,
        blends=False
    ):
        self.wind = wind
        u = -np.asarray(v)
        if (
            u.ndim != 1
            or not len(u)
            or not np.isfinite(u).all()
            or np.shape(line) != np.shape(u)
            or min(dv, b, np.min(bin_width)) <= 0.0
            or sigma_inst < 0.0
        ):
            raise ValueError("Invalid spectrum")
        lo, hi = (u - bin_width / 2.0)[:, None], (u + bin_width / 2.0)[:, None]
        grid = np.arange(lo.min() - 7 * sigma_inst + dv / 2.0, hi.max() + 7 * sigma_inst, dv)
        if sigma_inst > 0.0:
            response = ndtr((hi - grid) / sigma_inst) - ndtr((lo - grid) / sigma_inst)
        else:
            response = np.maximum(
                0.0, np.minimum(hi, grid + dv / 2.0) - np.maximum(lo, grid - dv / 2.0)
            )
        response /= response.sum(axis=1, keepdims=True)
        labels, index = np.unique(line, return_inverse=True)
        # Excited-state transitions are from Xu et al. (2023), Table 1.
        regions = {
            1193: (
                (1193.29, 0.575, False),
                (1190.42, 0.277, False),
                (1194.50, 0.737, True),
                (1197.39, 0.150, True),
            ),
            1526: ((1526.707, 0.133, False), (1533.45, 0.133, True)),
        }
        trans = []
        for j, k in enumerate(labels):
            if blends:
                ref = regions[k][0][0]
                trans.extend((j, lam / ref, f * lam, exc) for lam, f, exc in regions[k])
            else:
                trans.append((j, 1.0, LINES[k], float(k in (1265, 1309))))
        self.nobs = len(u)
        self.grid = (
            grid[0],
            dv,
            b,
            grouping,
            len(grid),
            len(labels),
            len(u),
            len(trans),
            np.asarray(trans, dtype=float),
            index.astype(np.intc),
            np.ascontiguousarray(response),
        )

    def predict(self, theta):
        x = np.ascontiguousarray(np.atleast_2d(theta), dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 6
            or not np.isfinite(x).all()
            or np.any(abs(x[:, [0, 1, 2, 4, 5]]) > 20)
            or np.any((x[:, 3] < 1.0) | (x[:, 3] > 2000.0))
        ):
            raise ValueError("Expected six coordinates with 1 <= sigma <= 2000")
        out = np.full((len(x), self.nobs), np.nan)
        backend()(*cooling(), self.wind.par, x, len(x), *self.grid, out)
        return out


class RelativeFlux:
    """Model a red-sideband-normalized spectrum including Si II* absorption."""

    def __init__(self, wind, v, line, **kwargs):
        name = wind.host["name"]
        ref = {"J1144+4012": (735.0, 150.0), "J1416+1223": (620.0, 180.0)}[name]
        center = np.r_[v, ref[0], 650.0]
        width = np.r_[np.full(len(v), 40.0), ref[1], 380.0]
        self.ref = np.where(line == 1193, -2, -1)
        self.flux = Flux(wind, center, np.r_[line, 1193, 1526], bin_width=width, **kwargs)

    def predict(self, theta):
        t = self.flux.predict(theta)
        with np.errstate(divide="ignore", invalid="ignore"):
            return t[:, :-2] / t[:, self.ref]
