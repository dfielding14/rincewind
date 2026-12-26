"""Physical scales and spherical cloud geometry shared by the spectral models."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .radial import centers, volumes

KPC = 3.0856775814913673e21  # cm
MSUN = 1.98847e33  # g


@dataclass(frozen=True)
class Units:
    """Physical length, speed and mass corresponding to one simulation unit."""

    length_kpc: float
    velocity_kms: float
    mass_msun: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if np.ndim(value) or not 0 < float(value) < np.inf:
                raise ValueError(f"{name} must be a finite, positive scalar")
            object.__setattr__(self, name, float(value))

    @property
    def length_cm(self):
        return self.length_kpc*KPC

    @property
    def velocity_cms(self):
        return self.velocity_kms*1.e5

    @property
    def mass_g(self):
        return self.mass_msun*MSUN

    @property
    def luminosity_erg_s(self):
        return self.mass_g*self.velocity_cms**3/self.length_cm


def bin_edges(values, name):
    """Check the boundaries of finite, possibly nonuniform bins."""
    x = np.asarray(values, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError(f"{name} must contain at least two finite, increasing edges")
    return x


class Snapshot(NamedTuple):
    """Shell integrals, primitives and current cloud geometry in code units."""

    x: np.ndarray
    q: np.ndarray
    cold_U: np.ndarray
    cloud_temperature: float
    radius: np.ndarray
    vc: np.ndarray
    volume: np.ndarray
    position: np.ndarray
    time: float


def snapshot(run, frame=-1):
    """Read one coupled frame. Empty shells have zero cloud speed and radius."""
    if "cold_classes" in run or "cloud_masses" in run:
        raise ValueError("This single-size observable requires one class. See docs/cloud-sizes.md")
    if "cold_U" not in run:
        raise ValueError("A coupled run with cold_U is required")
    x = bin_edges(run["edges"][frame], "edges")
    q = np.asarray(run["q"][frame], float)
    C = np.asarray(run["cold_U"][frame], float)
    T = float(run["cloud_temperature"])
    n = len(x)-1
    if (x[0] < 0 or q.shape != (n, 4) or C.shape != (n, 5) or not 0 < T < np.inf
            or not np.isfinite(q).all() or not np.isfinite(C).all()
            or np.any(q[:, [0, 2]] <= 0) or np.any(C[:, [0, 4]] < 0)):
        raise ValueError("Invalid shell geometry, gas state or cloud population")
    M, N = C[:, 0], C[:, 4]
    present = M > 0
    if np.any(present != (N > 0)):
        raise ValueError("Cloud mass and count must both be positive or both be zero")
    m = np.divide(M, N, out=np.zeros(n), where=present)
    vc = np.divide(C[:, 1], M, out=np.zeros(n), where=present)
    radius = np.cbrt(3/(4*np.pi)*m*T/q[:, 2])
    t = float(run["t"][frame]) if "t" in run else 0.
    return Snapshot(x, q, C, T, radius, vc, volumes(x), centers(x), t)
