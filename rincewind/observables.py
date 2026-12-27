"""Physical scales and cloud geometry shared by the spectral models."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .geometry import Fluted, SPHERE, from_run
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

    def to_radiation(self, *, mu=.62, X=.75):
        """CGS units with absorption's composition. Treat the mass fraction 1-X as He."""
        from .radiation import Units as RadiationUnits

        if not 0 < X <= 1:
            raise ValueError("Use a hydrogen mass fraction 0 < X <= 1")
        return RadiationUnits(self.length_cm, self.velocity_cms, self.mass_g,
                              mu=mu, helium=(1-X)/(4*X))


def bin_edges(values, name):
    """Check the boundaries of finite, possibly nonuniform bins."""
    x = np.asarray(values, float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError(f"{name} must contain at least two finite, increasing edges")
    return x


def cloud_pressure(run, frame, thermal):
    """Pressure confining the clouds (code units). Eddy support is opt-in."""
    if not run.get("cloud_confinement", False):
        return thermal
    if "pressure_total" not in run:
        raise ValueError("cloud_confinement requires pressure_total")
    p = np.asarray(run["pressure_total"][frame], float)
    if p.shape != thermal.shape or not np.all(np.isfinite(p) & (p > 0.)):
        raise ValueError("Expected a positive finite pressure_total per shell")
    return p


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
    geometry: object = None
    cloud_pressure: np.ndarray | None = None

    def check_view(self, view):
        """A tube area alone gives no off-axis path lengths or velocities."""
        if view not in ("spherical", "axis"):
            raise ValueError("Choose view='spherical' or view='axis'")
        if self.geometry is not None and view != "axis":
            raise ValueError("For a flow tube specify view='axis' for a central near-side ray")


def snapshot(run, frame=-1, *, cloud_class=None):
    """Read one coupled frame, with zero cloud speed and radius in empty cells.

    For multiple classes supply a zero-based index or cloud_class='all'.
    'all' keeps a leading class axis on cold_U, radius and vc, even for a
    single population. Gas and mesh arrays are shared by all classes.
    q[:, 2] is thermal. cloud_pressure includes any enabled eddy support.
    """
    if "cold_U" not in run and "cold_classes" not in run:
        raise ValueError("A coupled run with cold_U or cold_classes is required")
    x = bin_edges(run["edges"][frame], "edges")
    q = np.asarray(run["q"][frame], float)
    if "cold_classes" in run:
        C = np.asarray(run["cold_classes"][frame], float)
    else:
        C = np.asarray(run["cold_U"][frame], float)[None]
    T = float(run["cloud_temperature"])
    n = len(x)-1
    if C.ndim != 3 or not len(C) or C.shape[1:] != (n, 5):
        raise ValueError("Expected five cold integrals per class and cell")
    if "cloud_masses" in run and np.size(run["cloud_masses"]) != len(C):
        raise ValueError("cold_classes must resolve each launch mass")
    if cloud_class is None:
        if len(C) != 1:
            raise ValueError("Choose a cloud_class index or cloud_class='all' for multiple classes")
        C = C[0]
    elif isinstance(cloud_class, (int, np.integer)) and 0 <= cloud_class < len(C):
        C = C[int(cloud_class)]
    elif cloud_class != "all":
        raise ValueError("Invalid cloud_class index")
    if (x[0] < 0 or q.shape != (n, 4) or not 0 < T < np.inf
            or not np.isfinite(q).all() or not np.isfinite(C).all()
            or np.any(q[:, [0, 2]] <= 0) or np.any(C[..., [0, 4]] < 0)):
        raise ValueError("Invalid shell geometry, gas state or cloud population")
    M, N = C[..., 0], C[..., 4]
    present = M > 0
    if np.any(present != (N > 0)):
        raise ValueError("Cloud mass and count must both be positive or both be zero")
    m = np.divide(M, N, out=np.zeros_like(M), where=present)
    vc = np.divide(C[..., 1], M, out=np.zeros_like(M), where=present)
    p = cloud_pressure(run, frame, q[:, 2])
    radius = np.cbrt(3/(4*np.pi)*m*T/p)
    t = float(run["t"][frame]) if "t" in run else 0.
    tube = from_run(run)
    if isinstance(tube, Fluted) and tube.factor == 1. and tube.omega == SPHERE:
        tube = None
    return Snapshot(x, q, C, T, radius, vc, volumes(x, tube), centers(x, tube), t, tube, p)
