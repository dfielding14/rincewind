"""Passive O I through O IX in a low-density plasma. See docs/radiation-oxygen.md."""

from functools import cache
from importlib.resources import files

import numpy as np
from scipy.interpolate import CubicSpline

from ._oxygen_photo import EDGES, THRESHOLD, cross_sections
from .atoms import _positive
from .remap import advection, remap


# Probability of a single electron leaving after O I–V K ionization.
# Kaastra & Mewe (1993), Cloudy C17.03 data/mewe_nelectron.dat.
_SINGLE = np.array([.0094, .0109, .0129, .0096, 0., 1., 1., 1.])


@cache
def _table():
    with files(__package__).joinpath("oxygen_rates.txt").open() as stream:
        data = np.loadtxt(stream)
    return CubicSpline(data[:, 0], data[:, 1:], extrapolate=False)


def rates(temperature):
    """CHIANTI ionization and recombination coefficients in cm³/s, each [N,8].

    Column q connects charge states q and q+1. Interpolate log coefficients
    in log temperature (K). Exponentially small impact rates can underflow.
    """
    logT = np.log10(_positive(temperature, "temperatures"))
    table = _table()
    grid = table.x
    if np.any((logT < grid[0]) | (logT > grid[-1])):
        raise ValueError(f"Oxygen rates cover log10(T/K) = {grid[0]} to {grid[-1]}")
    values = 10.**table(logT)
    return values[:, :8], values[:, 8:]


def _transitions(temperature, ne, photo, inner):
    impact, rec = rates(temperature)
    ne = np.broadcast_to(np.asarray(ne, float), (len(rec),))[:, None]
    photo = np.broadcast_to(np.asarray(photo, float), rec.shape)
    inner = np.broadcast_to(np.asarray(inner, float), rec.shape)
    if any(np.any(a < 0) or not np.isfinite(a).all() for a in (ne, photo, inner)):
        raise ValueError("Electron density and photoionization rates must be finite and nonnegative")
    if np.any(inner[:, 5:]):
        raise ValueError("Only O I–V have separate K-shell rates")
    return ne*impact + photo + _SINGLE*inner, ne*rec, (1-_SINGLE)*inner


def equilibrium(temperature, *, ne=1., photo=0., inner=0.):
    """Equilibrium fractions [N,9] with fixed ne (cm⁻³) and rates [N,8] (s⁻¹).

    Defaults give collisional ionization equilibrium, independent of ne.
    Fold the photon flux through cross_sections() for photo and through
    cross_sections(..., inner=True) for inner.
    """
    ion, rec, auger = _transitions(temperature, ne, photo, inner)
    if np.any(rec == 0):
        raise ValueError("Equilibrium requires positive electron density")
    # Balance current between q and q+1. Auger events from q-1 and q
    # can both cross this boundary. Start with relative population x[0]=1.
    logx = np.zeros((len(rec), 9))
    with np.errstate(divide="ignore"):
        for q in range(8):
            up = logx[:, q] + np.log(ion[:, q] + auger[:, q])
            if q > 0:
                up = np.logaddexp(up, logx[:, q-1] + np.log(auger[:, q-1]))
            logx[:, q+1] = up - np.log(rec[:, q])
    x = np.exp(logx - logx.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def _fractions(values, shape):
    x = np.asarray(values, float)
    if (x.shape[-1:] != (9,) or not np.all(np.isfinite(x) & (x >= 0))
            or not np.allclose(x.sum(-1), 1., rtol=0., atol=1.e-12)):
        raise ValueError("Need nine nonnegative oxygen fractions summing to one")
    return np.broadcast_to(x, shape)


def step(temperature, ne, fractions, dt, *, photo=0., inner=0.):
    """Advance fractions [N,9] for dt seconds at the rates used by equilibrium().

    Backward Euler gives a banded matrix. Write the diagonal pivot as
    d + ion + auger to avoid subtracting nearly equal terms in stiff gas.
    Only nonnegative terms enter the forward and backward sweeps.
    """
    if not 0 < dt < np.inf:
        raise ValueError("Need a positive finite duration in seconds")
    ion, rec, auger = _transitions(temperature, ne, photo, inner)
    ion *= dt
    rec *= dt
    auger *= dt
    x = _fractions(fractions, (len(ion), 9)).copy()
    pivot = np.empty_like(ion)
    d = 1.
    for q in range(8):
        pivot[:, q] = d + ion[:, q] + auger[:, q]
        x[:, q+1] += x[:, q] * (ion[:, q] / pivot[:, q])
        if q < 5:
            # Eliminating q sends some of its population straight to q+2.
            # The path q+1 -> q -> q+2 adds to the next upward link.
            jump = auger[:, q] / pivot[:, q]
            x[:, q+2] += x[:, q] * jump
            ion[:, q+1] += rec[:, q] * jump
        d = 1. + rec[:, q] * (d / pivot[:, q])
    x[:, 8] /= d
    for q in reversed(range(8)):
        x[:, q] = (x[:, q] + rec[:, q]*x[:, q+1]) / pivot[:, q]
    return x


def evolve(data, gas, *, initial=None, wind=None, reservoir=None, substeps=1):
    """Oxygen fractions [time, shell, 9] for snapshots and their H/He solution.

    Pass the same data and the result of radiation.evolve(..., save_flux=True).
    Keep the interval-mean scalar flux fixed and interpolate T and ne
    between snapshots. Use the H/He mass remap with uniform oxygen abundance.
    Defaults are initial CIE, bare nuclei injected and the initial outer
    composition for inflow. The gas and photons are unchanged.
    """
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if "geometry_kind" in data:
        raise ValueError("Oxygen advection needs full spherical shells")
    if "cold_U" in data or "cold_classes" in data:
        raise ValueError("Single-phase oxygen advection cannot account for cloud mass exchange")
    if "flux" not in gas:
        raise ValueError("Need radiation.evolve(..., save_flux=True)")
    mass = np.asarray(data["U"])[..., 0]
    nt, n = mass.shape
    dt = np.diff(gas["t"])
    dt_code = np.diff(data["t"])
    T, ne, flux = (np.asarray(gas[k]) for k in ("temperature", "ne", "flux"))
    sigma = cross_sections(gas["energy"])
    k_shell = cross_sections(gas["energy"], inner=True)
    if (nt < 2 or T.shape != mass.shape or ne.shape != mass.shape
            or dt_code.shape != (nt-1,) or dt.shape != dt_code.shape
            or not np.all(dt_code > 0) or not np.all(dt > 0)
            or flux.shape != (nt-1, 2, n, sigma.shape[1])):
        raise ValueError("Need matching H/He and hydro snapshots and interval fluxes")
    injection, sinks = advection(data)
    order = gas.get("remap_order", 1)
    x = equilibrium(T[0]) if initial is None else _fractions(initial, (n, 9))
    wind = _fractions([0]*8 + [1] if wind is None else wind, (9,))
    reservoir = _fractions(x[-1] if reservoir is None else reservoir, (9,))
    states = [x]
    for i, duration in enumerate(dt):
        field = flux[i].sum(axis=0)
        photo, inner = field @ sigma.T, field @ k_shell.T
        old = mass[i]
        for k in range(1, substeps+1):
            w = k/substeps
            new = (1-w)*mass[i] + w*mass[i+1]
            x = remap(x, old, new, injection*(dt_code[i]/substeps),
                      sinks[i]/substeps, wind, reservoir, order=order)
            x = step((1-w)*T[i]+w*T[i+1], (1-w)*ne[i]+w*ne[i+1], x,
                     duration/substeps, photo=photo, inner=inner)
            old = new
        states.append(x)
    return np.stack(states)
