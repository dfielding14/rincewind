"""Spherical hot wind carrying warm groups with small cool clouds.

Read ENVELOPE.md for the flux, fixed-temperature and locking assumptions.
Run references/cooling.py once. A C++17 compiler is needed on first use.
"""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .steady import cooling, load_hosts

PC = 3.0856775814913673e18
MP = 1.67262192369e-24
MH = MP / 0.75
MSYR = 1.98847e33 / 31557600.0
TC = 1e4 * 1.380649e-16 / (0.62 * MP * 1.0e10)
POWER = 4.3e41 / (MSYR * 1.0e10)
HOST = "J1416+1223"

# The first nine quantities are the physical state. Integral sources follow.
STATE = ("hot", "group", "v", "u", "theta_h", "variance", "zh", "zw", "zc")
INTEGRAL = (
    "gravity",
    "hot_rad",
    "warm_rad",
    "mix_rad",
    "coll_rad",
    "momentum",
    "pickup",
    "shed",
    "drag",
    "lock",
    "heat",
    "saturated",
    "dissipated",
    "pickup_force",
    "cold_rad",
)
LOCAL = (
    "nh_h",
    "fill",
    "radius_pc",
    "dlogP",
    "d_pickup",
    "d_shed",
    "d_drag",
    "d_lock",
    "d_heat",
    "d_sat",
    "d_diss",
    "d_stir",
    "d_warm",
    "d_mix",
    "d_coll",
    "d_cold",
)
NAMES = STATE + INTEGRAL + LOCAL
ERROR = (
    "ok",
    "mass or abundance",
    "hot phase reaches warm temperature",
    "hot sonic transition",
    "group sonic transition",
    "volume filling",
    "large envelope",
    "step limit",
    "launch power",
    "pressure rise or insufficient heat",
)


@lru_cache
def kernel():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "group.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
        f = ct.CDLL(str(lib)).envelope
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i, f64 = ct.c_int, ct.c_double
    f.argtypes = [a, a, a, i, i, a, a, i, f64, f64, i, a, i, a]
    f.restype = i
    return f


class InvalidWind(ValueError):
    """No smooth supersonic branch meeting the declared physical cuts."""


class Envelope:
    """A two-surface wind with independent hot and group velocities.

    psi is the cold volume fraction within an envelope. Cold and warm
    material share a velocity, through an explicitly measured constraint
    force. Mixing, loss, drag and heat flux all react on the hot flow.
    """

    def __init__(
        self,
        shells=60,
        *,
        extent=10.0,
        mach=1.5,
        drag=0.5,
        area=1 / 3,
        collision=0.1,
        stirred=0.0,
        recycle=0.0,
        warm_rate=1.0,
        cold_rate=0.0,
        net=False,
        fillmax=0.1,
        maxstep=0.02,
        max_steps=8000,
        require_heat=False,
        host=None
    ):
        self.host = load_hosts()[HOST] if host is None else host
        fields = [self.host[k] for k in ("sfr", "r50_kpc", "Zcool", "vcirc")]
        if not np.isfinite(fields).all() or min(fields[:3]) <= 0.0 or fields[3] < 0.0:
            raise ValueError("Invalid wind host")
        self.mach, self.maxstep = mach, maxstep
        self.stirred = stirred
        self.max_steps = int(max_steps)
        if not (
            np.isfinite([mach, extent, maxstep]).all()
            and mach > 1
            and int(shells) == shells
            and shells > 1
            and extent > 1
            and min(drag, area, warm_rate, cold_rate) >= 0
            and 0 <= recycle <= 1
            and 0 <= stirred <= 1
            and 0 <= collision <= 1
            and 0 < fillmax < 1
            and maxstep > 0
            and self.max_steps >= 1
        ):
            raise ValueError("Invalid geometry or closure")
        self.params = (
            drag,
            area,
            collision,
            stirred,
            recycle,
            warm_rate,
            fillmax,
            int(net),
            cold_rate,
            int(require_heat),
        )
        self.x = np.linspace(0.0, np.log(extent), 2 * int(shells) + 1)
        self.r = self.host["r50_kpc"] * np.exp(self.x)
        self.edges = self.r[::2]
        self.rate = self.host["sfr"] * MSYR
        self.power = self.rate * 1.0e10

    def solve(
        self,
        eta_h,
        eta_c,
        u0,
        sigma,
        temp_w,
        psi,
        radius_pc,
        exposure,
        energy=1.0,
        *,
        faces=False,
        net_cooling=None
    ):
        """Return the state at shell centers or at all faces and centers.

        Mass fluxes are in units of star formation rate. Temperature is in
        K, velocities in km/s. All phases draw from the total launch power
        energy times 4.3e41 erg/s per solar mass formed per year.
        Supply optional net_cooling of shape (number of edges, 2) to
        replace the cold and warm losses in erg cm^3 / s per nH^2.
        """
        if not (
            0 < psi < 1
            and 0 <= exposure <= 1
            and temp_w > 1e4
            and min(eta_h, eta_c, u0, radius_pc, energy) > 0
            and sigma >= 0
        ):
            raise ValueError("Invalid initial state")
        ratio = temp_w / 1e4
        cold = psi / (psi + (1.0 - psi) / ratio)
        theta_g = TC * (cold + (1.0 - cold) * ratio)
        group = eta_c / cold
        s = sigma**2
        hot_power = POWER * energy - group * (0.5 * u0 * u0 + 2.5 * (theta_g + s))
        if hot_power <= 0:
            raise InvalidWind(ERROR[8])
        M2 = 5 / 3 * self.mach**2
        th = hot_power / (eta_h * (0.5 * M2 + 2.5))
        v = np.sqrt(th * M2)
        Z0 = self.host["Zcool"]
        init = np.array([eta_h, group, v, u0, th, s, 2.0, Z0, Z0])
        par = np.array(
            [
                self.host["sfr"],
                self.host["r50_kpc"],
                self.host["vcirc"],
                temp_w,
                cold,
                radius_pc,
                exposure,
                *self.params,
            ]
        )
        if not (np.isfinite(par).all() and np.isfinite(init).all()):
            raise ValueError("Nonfinite state")
        profile = np.empty((0, 2))
        if net_cooling is not None:
            profile = np.ascontiguousarray(net_cooling, dtype=float)
            if (
                profile.shape != (len(self.edges), 2)
                or not np.isfinite(profile).all()
                or np.any(profile < 0.0)
            ):
                raise ValueError("Expected nonnegative cold and warm cooling at shell edges")
        rows = np.empty((len(self.x), len(NAMES)))
        code = kernel()(
            *cooling(),
            par,
            init,
            len(rows),
            self.x[-1],
            self.maxstep,
            self.max_steps,
            profile,
            len(profile),
            rows
        )
        if code:
            raise InvalidWind(ERROR[code])
        take = slice(None) if faces else slice(1, None, 2)
        p = dict(zip(NAMES, rows[take].T))
        p["r_kpc"] = self.r[take]
        p["cold"] = cold * p["group"]
        p["warm"] = (1.0 - cold) * p["group"]
        p["nh_c"] = p["nh_h"] * p["theta_h"] / TC
        p["nh_w"] = p["nh_c"] / ratio
        p["bulk"] = np.sqrt(p["variance"])
        p["psi"], p["temp_w"], p["theta_g"] = psi, temp_w, theta_g
        return p

    def spectra(self, p, nfrag=1000.0, si_fraction=0.1):
        """Build shell luminosities and Si II inputs for the two apertures.

        Fixed-temperature cold gas is assumed ionized. The effective Si II
        fraction includes depletion. It can be a scalar or a radial array.
        """
        if (
            not np.isfinite(nfrag)
            or not np.isfinite(si_fraction).all()
            or nfrag <= 0.0
            or np.any(np.asarray(si_fraction) < 0.0)
            or np.any(np.asarray(si_fraction) > 1.0)
        ):
            raise ValueError("Invalid silicon fraction or cloud number")
        if len(p["v"]) != len(self.edges) - 1:
            raise ValueError("Use the shell centers")
        dr = 1000.0 * PC * np.diff(self.edges)
        rg = p["radius_pc"] * PC
        rf = rg * (p["psi"] / nfrag) ** (1 / 3)
        ne = p["nh_c"] / 0.93
        dH = 2.0 * rf * p["nh_c"]
        silicon = 3.24e-5 * p["zc"] * si_fraction * dH
        group_hits = 0.75 * p["fill"] * dr / rg
        cloud_hits = 1.5 * p["psi"] * rg / rf
        time = dr / (p["u"] * 1.0e5)
        light_c = 3.56e-25 * (self.rate / MH) * time * p["cold"] * ne
        # The high-T power law here is an extrapolation tested separately.
        ratio = p["temp_w"] / 1e4
        light_w = light_c * p["warm"] / p["cold"] * ratio ** (-1.9)
        opt_c = (p["u"], light_c, np.sqrt(p["variance"] + 0.62 * TC))
        opt_w = (p["u"], light_w, np.sqrt(p["variance"] + 0.62 * TC * ratio))
        uv = (p["u"], group_hits, cloud_hits, silicon, ne, 2.43, p["bulk"])
        return opt_c, opt_w, uv, dH


def budgets(p):
    """These four expressions should be independent of radius."""
    h, g, v, u, th, s = [p[k] for k in STATE[:6]]
    t = p["theta_g"]
    mass = h + g
    metal = h * p["zh"] + p["warm"] * p["zw"] + p["cold"] * p["zc"]
    momentum = h * (v + th / v) + g * (u + (t + s) / u) - p["momentum"]
    energy = h * (0.5 * v * v + 2.5 * th) + g * (0.5 * u * u + 2.5 * (t + s))
    for k in ("gravity", "hot_rad", "warm_rad", "mix_rad", "coll_rad", "cold_rad"):
        energy = energy + p[k]
    return mass, metal, momentum, energy
