"""Direct integration of a steady, spherical Rincewind cloud wind.

No simulation grid or interpolation in wind parameters is used. A C++17
compiler is required to build the CPU kernel on first use.
"""
import csv
import ctypes as ct
import os
from pathlib import Path
import subprocess
from functools import lru_cache
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = (
    "vpeak",
    "hwhm",
    "log_nh",
    "hits",
    "log_ne",
    "mix_fraction",
    "rad_fraction",
    "eta_cool_out",
    "eta_hot_out",
    "eta_shell",
    "eta_bulk",
    "max_fill",
    "max_size",
    "log_nh_all",
)
RADIAL = (
    "r_r50",
    "dlogr",
    "u",
    "v",
    "nh_c",
    "nh_h",
    "T",
    "hot",
    "cool",
    "mass",
    "radius_pc",
    "zh",
    "zc",
    "dnh",
    "hits",
    "xi",
    "mix",
    "rad",
    "merge",
    "growth",
    "loss",
)
ERRORS = (
    "ok",
    "nonpositive flux",
    "no supersonic solution",
    "cooled hot phase",
    "stalled clouds",
    "destroyed clouds",
    "cloud filling limit",
    "cloud size limit",
    "resolution limit",
    "undefined column summary",
)
LAWS = {"fb22": (2.0, 0), "fb22-low": (1 / 3, 0), "fb22-net": (2.0, 1), "ng24-loss": (2.0, 2)}


def load_hosts(path=HERE / "data" / "summary" / "xu2026.csv"):
    with Path(path).open() as f:
        return {
            row["name"]: {
                k: v if k in ("name", "sample") else float(v or "nan") for k, v in row.items()
            }
            for row in csv.DictReader(f)
        }


@lru_cache
def backend():
    # Keep the binary outside the project. On Linux the open library
    # remains mapped after the temporary directory is removed.
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "steady.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(HERE / "steady.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        f = ct.CDLL(str(lib)).predict
    vec = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i = ct.c_int
    f.argtypes = [
        vec,
        vec,
        vec,
        i,
        i,
        vec,
        vec,
        i,
        vec,
        np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS"),
        ct.c_void_p,
        i,
        ct.c_double,
    ]
    f.restype = None
    return f


@lru_cache
def cooling(path=HERE / "references" / "cooling.npz"):
    with np.load(path) as tab:
        t, n = (np.ascontiguousarray(tab[k], dtype=float) for k in ("logt", "logn"))
        rates = np.ascontiguousarray(np.stack((tab["hhe"], tab["metal"]), -1), dtype=float)
    if (
        rates.shape != (len(t), len(n), 2)
        or min(len(t), len(n)) < 2
        or not all(np.all(np.diff(v) > 0) for v in (t, n))
        or not all(np.isfinite(v).all() for v in (t, n, rates))
    ):
        raise ValueError("Invalid cooling table")
    return t, n, rates, len(t), len(n)


class Wind:
    """Predict H-column summaries and cloud diagnostics for one galaxy.

    theta = (log10 eta_hot, log10 eta_cool, log10 m0/Msun, sigma_LOS in km/s).
    'local' injects clouds matched to the local state, so eta_cool then
    normalizes the number flux and does not equal the supplied mass flux.
    """

    def __init__(
        self,
        host,
        law="fb22",
        extent=10.0,
        resolution=1.0,
        *,
        area=None,
        drag=0.5,
        turb=0.1,
        fillmax=0.1,
        sizemax=0.1,
        u0=30.0,
        energy=4.3e41,
        launch="fixed",
        metal_weight=False,
        blue_max=0.0
    ):
        area0, branch = LAWS[law]
        if not np.isfinite(blue_max) or blue_max < 0.0:
            raise ValueError("blue_max must be zero (all blue velocities) or positive")
        self.blue_max = float(blue_max)
        self.room = 32768 + int(34000 * max(0.0, resolution - 1.0))
        self.host = host
        self.par = np.array(
            [
                host["sfr"],
                host["r50_kpc"],
                host["vcirc"],
                host["Zcool"],
                extent,
                resolution,
                area0 if area is None else area,
                drag,
                turb,
                fillmax,
                sizemax,
                u0,
                energy,
                branch,
                int(launch == "local"),
                int(metal_weight),
            ]
        )
        if (
            not np.isfinite(self.par).all()
            or np.any(self.par < 0)
            or np.any(self.par[[0, 1, 3, 5, 9, 10, 11, 12]] <= 0)
            or extent < 4 / 3
            or launch not in ("fixed", "local")
        ):
            raise ValueError("Invalid wind parameters")

    def _predict(self, coords, rows=None):
        x = np.ascontiguousarray(np.atleast_2d(coords), dtype=float)
        if (
            x.ndim != 2
            or x.shape[1] != 4
            or not np.isfinite(x).all()
            or np.any(abs(x[:, :3]) > 20)
            or np.any(x[:, 3] < 1.0)
        ):
            raise ValueError("Expected three log parameters and sigma >= 1 km/s")
        out = np.full((len(x), len(KEYS)), np.nan)
        status = np.empty(len(x), dtype=np.intc)
        backend()(
            *cooling(),
            self.par,
            x,
            len(x),
            out,
            status,
            None if rows is None else rows.ctypes.data,
            self.room,
            self.blue_max
        )
        out[status < 0] = np.nan
        return out, status

    def predict(self, coords, return_status=False):
        """Batch output in KEYS order. Invalid solutions have NaN rows."""
        out, status = self._predict(coords)
        return (out, status) if return_status else out

    def radial(self, theta):
        """Return RK quadrature states and integrated shell contributions."""
        if np.shape(theta) != (4,):
            raise ValueError("Expected one vector")
        rows = np.empty((self.room, len(RADIAL)))
        _, (n,) = self._predict(theta, rows)
        if n < 0:
            raise ValueError(ERRORS[-n])
        return dict(zip(RADIAL, rows[:n].copy().T))
