"""Passive O I through O IX in a low-density plasma. See docs/radiation-oxygen.md."""

from functools import cache
from importlib.resources import files

import numpy as np
from scipy.interpolate import CubicSpline

from ._oxygen_photo import EDGES, THRESHOLD, cross_sections
from .atoms import _positive
from .remap import advection, remap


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


def _transitions(temperature, ne, photo):
    impact, rec = rates(temperature)
    ne = np.broadcast_to(np.asarray(ne, float), (len(rec),))[:, None]
    photo = np.broadcast_to(np.asarray(photo, float), rec.shape)
    if any(np.any(a < 0) or not np.isfinite(a).all() for a in (ne, photo)):
        raise ValueError("Electron density and photoionization rates must be finite and nonnegative")
    return ne*impact + photo, ne*rec


def equilibrium(temperature, *, ne=1., photo=0.):
    """Equilibrium fractions [N,9] with fixed ne (cm⁻³) and photo [N,8] (s⁻¹).

    Defaults give collisional ionization equilibrium, independent of ne.
    The population ratio across each transition is ionization/recombination.
    """
    ion, rec = _transitions(temperature, ne, photo)
    if np.any(rec == 0):
        raise ValueError("Equilibrium requires positive electron density")
    with np.errstate(divide="ignore"):
        ratios = np.log(ion) - np.log(rec)
    logx = np.column_stack((np.zeros(len(rec)), ratios.cumsum(axis=1)))
    x = np.exp(logx - logx.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def _fractions(values, shape):
    x = np.asarray(values, float)
    if (x.shape[-1:] != (9,) or not np.all(np.isfinite(x) & (x >= 0))
            or not np.allclose(x.sum(-1), 1., rtol=0., atol=1.e-12)):
        raise ValueError("Need nine nonnegative oxygen fractions summing to one")
    return np.broadcast_to(x, shape)


def step(temperature, ne, fractions, dt, *, photo=0.):
    """Advance fractions [N,9] at fixed T, ne and photo for dt seconds.

    Use backward Euler on the nearest-neighbor chain. Write the diagonal
    pivot at stage q as d[q]+ion[q] to avoid subtracting nearly equal
    terms during elimination. Only nonnegative terms enter either sweep.
    """
    if not 0 < dt < np.inf:
        raise ValueError("Need a positive finite duration in seconds")
    ion, rec = _transitions(temperature, ne, photo)
    ion *= dt
    rec *= dt
    x = _fractions(fractions, (len(ion), 9)).copy()
    pivot = np.empty_like(ion)
    d = 1.
    for q in range(8):
        pivot[:, q] = d + ion[:, q]
        x[:, q+1] += x[:, q] * (ion[:, q] / pivot[:, q])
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
        photo = flux[i].sum(axis=0) @ sigma.T
        old = mass[i]
        for k in range(1, substeps+1):
            w = k/substeps
            new = (1-w)*mass[i] + w*mass[i+1]
            x = remap(x, old, new, injection*(dt_code[i]/substeps),
                      sinks[i]/substeps, wind, reservoir, order=order)
            x = step((1-w)*T[i]+w*T[i+1], (1-w)*ne[i]+w*ne[i+1], x,
                     duration/substeps, photo=photo)
            old = new
        states.append(x)
    return np.stack(states)
