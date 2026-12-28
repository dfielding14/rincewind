"""Steady radiating shear layers on a prescribed cooling curve.

This diagnostic makes no change to the wind. Compare the light, material
requirements and thickness of each possible layer before interpreting a
steady solution. See docs/shear-layers.md.
"""

from dataclasses import dataclass

import numpy as np

from . import _shear


@dataclass(frozen=True)
class Layer:
    """A quadrature ordered by wind fraction, from the cloud to the wind.

    'light' gives fractions of the total bolometric power. Multiply 'mass'
    and 'volume' by the rate of mass capture to get the amount in each
    interval. 'available' is the energy lost per unit captured mass.
    """

    fraction: np.ndarray
    enthalpy: np.ndarray
    light: np.ndarray
    mass: np.ndarray
    volume: np.ndarray
    available: float
    maximum: float        # peak specific enthalpy, including any overshoot
    time: float           # D0 / v_in²
    thin_time: float      # estimate when the light-weighted wind/cloud ratio is small
    hot_density: float
    wind_ratio: float     # light-weighted mean of Y/(1-Y)
    temperature: np.ndarray | None = None   # kelvin when called from radhydro

    @property
    def wind_time(self):
        """Wind material in the layer divided by the uptake rate."""
        return self.mass @ self.fraction

    @property
    def cloud_time(self):
        """Resident cloud material in the layer divided by the uptake rate."""
        return self.mass @ (1. - self.fraction)

    def speed(self, diffusivity):
        """Normal speed at the hot boundary for transport amplitude D0."""
        if not np.isfinite(diffusivity) or diffusivity <= 0.:
            raise ValueError("Supply a positive transport amplitude")
        return np.sqrt(diffusivity / self.time)

    def width(self, diffusivity):
        """Distance from cloud to unperturbed wind for amplitude D0."""
        return self.speed(diffusivity) * self.hot_density * self.volume.sum()


def layers(enthalpy, density, loss, *, cold, hot, slip, exponent=1.):
    """Estimate steady fronts joining two gases at the same pressure.

    Supply an increasing table of specific enthalpy, density and net
    radiated power per volume. 'cold' and 'hot' are specific enthalpies.
    'slip' is the relative tangential velocity. Use consistent units.

    The thermal, momentum and material diffusivities are all
    D = D0 * (rho_hot / density)**exponent * (1 - wind_fraction)**2.
    Density, rho*D/(1-Y)² and its product with loss are interpolated
    linearly in enthalpy. No extrapolation or density adjustment is made.

    Returns a tuple. A rising profile comes first when one exists.
    The search for temperature reversals can miss closely spaced branches.
    """
    cold, hot, slip, exponent = map(float, (cold, hot, slip, exponent))
    h = np.asarray(enthalpy, float)
    rho = np.broadcast_to(np.asarray(density, float), h.shape)
    q = np.broadcast_to(np.asarray(loss, float), h.shape)
    if h.ndim != 1 or h.size < 2 or np.any(np.diff(h) <= 0.):
        raise ValueError("Specific enthalpy must increase along a one-dimensional table")
    if not (np.isfinite([cold, hot, slip, exponent]).all() and
            np.isfinite([h, rho, q]).all() and np.all(rho > 0.) and np.all(q >= 0.)):
        raise ValueError("Use finite inputs, positive density and nonnegative volumetric loss")
    if not h[0] <= cold < hot <= h[-1]:
        raise ValueError("Both enthalpies must be inside the table, with cold < hot")

    kinetic = .5 * slip**2
    available = hot - cold + kinetic
    k = kinetic / available
    # Heating by shear can carry gas past the temperature of the wind.
    end = max(hot, cold + available / (4. * k)) if k > .5 else hot
    if end > h[-1] and not np.isclose(end, h[-1], rtol=2.e-15, atol=0.):
        raise ValueError("Extend the table to the maximum adiabatic mixture enthalpy")
    edge = np.unique(np.r_[cold, h[(h > cold) & (h < end)], hot, min(end, h[-1])])
    hot_density = np.interp(hot, h, rho)
    g = (rho / hot_density)**(1. - exponent)
    rate = np.interp(edge, h, q * g)
    if not np.all(np.isfinite(rate)) or rate[0] <= 0.:
        raise ValueError("The insulated surface requires a positive one-sided loss")
    curve = _shear.Curve((edge - cold)/available, rate, k, (hot - cold)/available)
    thin = hot_density * available / (2. * curve.normal)

    profiles = []
    for ratio, x, power, gradient, length in curve.paths():
        y, e, intensity, dy = _shear.sample(x, power, gradient, length)
        light = intensity * (1. - y)
        r = dy @ (intensity * y)
        moment = 4.*k*(1.-k) + (1. - 2.*k + r)**2
        if not (abs(dy @ light - 1.) < 2.e-8 and np.min(dy * light) >= -1.e-12
                and abs(moment - ratio) < 2.e-7 * (1. + ratio)):
            raise ValueError("Could not close the energy budget along this path")
        enthalpies = cold + available * e
        time = thin * ratio
        volume = time / hot_density * (1. - y) * dy * np.interp(enthalpies, h, g)
        mass = volume * np.interp(enthalpies, h, rho)
        maximum = cold + available * x.max()
        profiles.append(Layer(y, enthalpies, dy*light, mass, volume, available,
                              maximum, time, thin, hot_density, r))
    if not profiles:
        raise ValueError("No resolved steady path between the cloud and wind")
    return tuple(profiles)
