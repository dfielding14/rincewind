"""Steady radiating shear layers on a prescribed cooling curve.

This diagnostic makes no change to the wind. Compare the light, material
requirements and thickness of each possible layer before interpreting a
steady solution. See docs/shear-layers.md.
"""

from dataclasses import dataclass

import numpy as np

from . import _shear, _shear_limits, _shear_stability
from ._shear_react import react


@dataclass(frozen=True)
class Layer:
    """A quadrature ordered by wind fraction, from the cloud to the wind.

    'light' gives radiated fractions of the incident power. Multiply 'mass'
    and 'volume' by the rate of mass capture to get the amount in each
    interval. 'available' is the incident energy per unit captured mass.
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
    to_cloud: float = 0.   # fraction of incident power conducted into the cloud
    stability: _shear_stability.Stability | None = None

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


def _prepare(enthalpy, density, loss, cold, hot, slip, exponent, to_cloud=0.):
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
    if not np.all(np.isfinite(rate)):
        raise ValueError("Supply finite weighted losses")
    if to_cloud == 0. and rate[0] <= 0.:
        raise ValueError("The insulated surface requires a positive one-sided loss")
    curve = _shear.Curve((edge - cold)/available, rate, k, (hot - cold)/available, to_cloud)
    thin = hot_density * available / (2. * curve.normal)
    return h, rho, g, curve, available, thin, hot_density


def layers(enthalpy, density, loss, *, cold, hot, slip, exponent=1., to_cloud=0.,
           refine=0, stability=False):
    """Estimate steady fronts joining two gases at the same pressure.

    Supply an increasing table of specific enthalpy, density and net
    radiated power per volume. 'cold' and 'hot' are specific enthalpies.
    'slip' is the relative tangential velocity. Use consistent units.
    'to_cloud' is the fraction of incident power conducted into the
    cloud. The default insulates the cloud. The weights in 'light' add
    up to 1 - to_cloud, even on a path with a temperature reversal.

    The thermal, momentum and material diffusivities are all
    D = D0 * (rho_hot / density)**exponent * (1 - wind_fraction)**2.
    Density, rho*D/(1-Y)² and its product with loss are interpolated
    linearly in enthalpy. No extrapolation or density adjustment is made.

    Returns a tuple. A rising profile comes first when one exists.
    The search for temperature reversals can miss closely spaced branches.
    Set refine to 1, 2, 4, ... to sample each solution more densely,
    especially near the two ends, before transporting reacting species.
    stability=True also tests for growing real modes at fixed uptake.
    """
    to_cloud = float(to_cloud)
    if not 0. <= to_cloud < 1.:
        raise ValueError("Choose to_cloud in [0, 1)")
    if not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError("Choose a nonnegative integer refinement")
    h, rho, g, curve, available, thin, hot_density = _prepare(
        enthalpy, density, loss, cold, hot, slip, exponent, to_cloud)
    k, cold = curve.k, float(cold)

    profiles = []
    for ratio, x, power, gradient, length in curve.paths():
        y, e, intensity, dy = _shear.sample(x, power, gradient, length, refine)
        light = intensity * (1. - y)
        r = dy @ (intensity * y)
        moment = 4.*k*(1.-k) - to_cloud**2 + (1. - 2.*k + r)**2
        if not (abs(dy @ light / (1.-to_cloud) - 1.) < 2.e-8 and np.min(dy * light) >= -1.e-12
                and abs(moment - ratio) < 2.e-7 * (1. + ratio)):
            raise ValueError("Could not close the energy budget along this path")
        enthalpies = cold + available * e
        time = thin * ratio
        volume = time / hot_density * (1. - y) * dy * np.interp(enthalpies, h, g)
        mass = volume * np.interp(enthalpies, h, rho)
        maximum = cold + available * x.max()
        thin_time = thin * (1.-to_cloud)*(1.+to_cloud)
        modes = None
        if stability:
            decreasing = _shear_stability.decreasing(h, rho, g, cold, maximum)
            modes = _shear_stability.response(curve, ratio, x, power, gradient, length, decreasing)
        profiles.append(Layer(y, enthalpies, dy*light, mass, volume, available, maximum,
                              time, thin_time, hot_density, r/(1.-to_cloud),
                              to_cloud=to_cloud, stability=modes))
    if not profiles:
        raise ValueError("No resolved steady path between the cloud and wind")
    return tuple(profiles)


@dataclass(frozen=True)
class Limits:
    """Lower bounds for every steady layer, with a thin-front estimate."""

    time: float          # D0/v_in²
    volume: float        # layer volume / uptake rate
    cloud_time: float    # resident cloud mass / uptake rate
    wind_time: float     # resident wind mass / uptake rate
    light_error: float   # minimum error of the thin cumulative light fraction
    thin_time: float     # estimate, can lie on either side of the true time


def limits(enthalpy, density, loss, *, cold, hot, slip, exponent=1., to_cloud=0.):
    """Test the material requirements without solving for a layer.

    Use the same inputs as layers(). Multiply volume, cloud_time and
    wind_time by the capture rate. If any exceeds its local supply,
    the steady prescription fails at that rate. The bounds cover
    temperatures that rise past the wind temperature and return to it.
    'to_cloud' is the fraction of incident power conducted into the
    cloud. 'light_error' is also a fraction of the incident power.
    See docs/layer-limits.md.
    """
    to_cloud = float(to_cloud)
    if not 0. <= to_cloud < 1.:
        raise ValueError("Choose to_cloud in [0, 1)")
    h, rho, g, curve, energy, thin, hot_density = _prepare(
        enthalpy, density, loss, cold, hot, slip, exponent, to_cloud)
    edge = float(cold) + energy * curve.x
    ratio = np.interp(edge, h, rho)/hot_density
    eta, budget = _shear_limits.budgets(curve, ratio, np.interp(edge, h, g), to_cloud)
    tau = thin*eta
    volume, cloud_mass, wind_mass = tau*budget
    error = _shear_limits.light_error(curve, to_cloud, eta)
    return Limits(tau, volume/hot_density, cloud_mass, wind_mass,
                  error, thin*(1.-to_cloud)*(1.+to_cloud))
