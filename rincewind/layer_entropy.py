"""Pressure and energy of random motions in one radiating shear layer.

A constant fraction of the heat exchanged along the isobar goes into
random motions. Their dissipation is then nonnegative at every point.
Both boundary dispersions and the added wind energy are explicit.
See docs/layer-entropy.md for the budgets and limitations.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import expm1, log1p

import numpy as np
from scipy.optimize import brentq

from . import shear

CP = 2.5  # specific random enthalpy per one-dimensional velocity variance


def _bin(x, share):
    """Equilibrium pressure fraction and decay exponent for slope d(theta)/dh."""
    p = share / (share + CP*(1.-share)*x)
    decay = x / (1.5*x + share*(1.-CP*x))
    return p, decay


def _increase(target, a, b, n):
    """Solve target = a*u + b*[1-(1+u)^(-n)] for u = change in (P/rho)/(P/rho)."""
    # The left-to-right propagation calls this once per knot. The inverse
    # calculation solves for all the requested states at once.
    scalar = np.isscalar(target)
    log, exp = (log1p, expm1) if scalar else (np.log1p, np.expm1)
    complete = bool if scalar else np.all
    u = target/a
    for _ in range(60):
        change = exp(-n*log(u))
        delta = (target-a*u+b*change) / (a+b*n*(1.+change)/(1.+u))
        done = abs(delta) <= 2.e-14*(1.+u)
        if complete(done):
            return u+delta
        u = max(0., u+delta) if scalar else np.maximum(0., u+delta)
    raise ValueError("Could not resolve the pressure change across a thermal bin")


def _variance(theta, x, start, share):
    """Integrate exactly along each linear segment of the thermal isobar."""
    p, decay = _bin(x, share)
    slope = CP*(1.-share)*x / (share + CP*(1.-share)*x)
    S = np.empty(len(theta))
    S[0] = start
    for i, change in enumerate(np.diff(theta)):
        total = S[i] + theta[i]
        u = _increase(change/total, slope[i], S[i]/total-p[i], decay[i])
        z = expm1(-decay[i]*log1p(u))
        S[i+1] = S[i]*(1.+z) + p[i]*total*(u-z)
    return S


def _share(theta, slopes, cold, hot):
    """Match the incoming variance on the regular, rising thermal branch."""
    low, high = cold+theta[0], hot+theta[-1]
    if high <= low:
        raise ValueError("Total pressure per mass must rise between the boundaries")
    retained = cold*(low/high)**(2./3.)
    if np.isclose(hot, retained, rtol=2.e-14, atol=0.):
        return 0.
    if hot < retained:
        raise ValueError("Wind variance is below adiabatic expansion of cloud motions")

    # The ideal-gas share bounds the true share from above when binding
    # increases. The second cap keeps the gas enthalpy increasing.
    ideal = (hot-retained) / (high-low*(low/high)**(2./3.))
    ceiling = .6 + .4*cold/low
    hi = min(ideal*(1.+1.e-9), ceiling*(1.-1.e-12))

    def residual(s):
        return _variance(theta, slopes, cold, s)[-1] - hot

    if residual(hi) < 0.:
        raise ValueError("Cannot match these dispersions with a rising thermal table")
    return brentq(residual, 0., hi, xtol=1.e-14*hi)


def _loss(cooling, gas, rho):
    value = np.broadcast_to(cooling(gas, rho), np.shape(gas))
    if np.any(value < 0.) or not np.isfinite(value).all():
        raise ValueError("Supply finite nonnegative volumetric losses")
    return value


@dataclass(frozen=True)
class State:
    """Gas properties at one or more total excess enthalpies."""

    gas_enthalpy: np.ndarray
    density: np.ndarray
    variance: np.ndarray       # one component of random velocity, squared
    loss: np.ndarray           # radiated power per volume
    temperature: np.ndarray | None


@dataclass(frozen=True)
class Isobar:
    """A supported table in energy per mass above the cold boundary."""

    pressure: float
    share: float
    hot: float
    imported: float            # wind minus cloud random enthalpy per mass
    enthalpy: np.ndarray       # gas plus random, relative to the cold endpoint
    gas_enthalpy: np.ndarray
    density: np.ndarray
    variance: np.ndarray
    loss: np.ndarray
    logT: np.ndarray | None
    _slopes: np.ndarray
    _cooling: Callable

    @property
    def cold(self):
        return 0.

    def state(self, b):
        """Invert the supported isobar and reevaluate losses at the actual density."""
        b = np.asarray(b, float)
        if not np.isfinite(b).all() or np.any(b < 0.) or np.any(b > self.enthalpy[-1]):
            raise ValueError("Excess enthalpy outside the supported table")
        i = np.searchsorted(self.enthalpy, b, side="right") - 1
        i = np.minimum(i, len(self.enthalpy)-2)
        x, s = self._slopes[i], self.variance[i]
        total = self.pressure/self.density[i]
        p, decay = _bin(x, self.share)
        a = CP*x / (self.share + CP*(1.-self.share)*x)
        db = b-self.enthalpy[i]
        u = _increase(x*db/total, a, (1.-CP*x)*(s/total-p), decay)
        z = np.expm1(-decay*np.log1p(u))
        ds = s*z+p*total*(u-z)
        rho = self.density[i]/(1.+u)
        gas = self.gas_enthalpy[i]+db-CP*ds
        T = None if self.logT is None else 10.**np.interp(gas, self.gas_enthalpy, self.logT)
        return State(gas, rho, s+ds, _loss(self._cooling, gas, rho), T)

    def layers(self, slip, *, to_cloud=0., refine=0, stability=False):
        """Return steady paths with total excess enthalpy and optional temperature.

        The wind pays self.hot + slip**2/2 per gram. The fraction to_cloud
        refers to that power. The piecewise-linear loss and stability
        analysis use the table resolution. Mass uses the exact density.
        """
        paths = shear.layers(self.enthalpy, self.density, self.loss, cold=0.,
                             hot=self.hot, slip=slip, to_cloud=to_cloud,
                             refine=refine, stability=stability)
        result = []
        for path in paths:
            q = self.state(path.enthalpy)
            result.append(replace(path, mass=path.volume*q.density, temperature=q.temperature))
        return tuple(result)

    def properties(self, energy):
        """Return the (velocity fraction, enthalpy fraction) callback for evolution."""
        if not np.isfinite(energy) or energy < self.hot:
            raise ValueError("Supply total incident energy including slip")
        if self.logT is None:
            raise ValueError("Supply a temperature table for time evolution")

        def evaluate(velocity, fraction):
            q = self.state(energy*np.asarray(fraction))
            return q.temperature, q.density, q.variance, q.loss

        return evaluate


def table(enthalpy, theta, cooling, *, cold, hot, pressure, cold_variance,
          hot_variance, logT=None, refine=0):
    """Build a constant-pressure thermal table with a specified random stress.

    Supply gas specific enthalpy (including binding), thermal pressure
    per density theta, and optional log10 temperature [K]. cold and hot
    are gas enthalpies. The two variances are one-dimensional, and
    pressure includes the random component. Use consistent units.

    cooling(gas_enthalpy, density) returns power per volume, with any
    density-dependent quenching evaluated at the supplied density.
    refine inserts this many extra knots per gas interval for the steady
    loss interpolation. The state inversion is exact within each linear
    segment of theta(enthalpy). The table starts at cold and extends
    through hot to the end of the supplied thermal curve. The supplied
    donors replace thermal knots within 1.e-12 in relative enthalpy.
    """
    h, t = np.asarray(enthalpy, float), np.asarray(theta, float)
    if (h.ndim != 1 or len(h) < 2 or t.shape != h.shape
            or not np.isfinite([h, t]).all() or np.any(np.diff(h) <= 0.)):
        raise ValueError("Supply increasing gas enthalpies and thermal pressure per density")
    if (not h[0] <= cold < hot <= h[-1] or not np.isfinite(pressure) or pressure <= 0.
            or not np.isfinite([cold_variance, hot_variance]).all()
            or min(cold_variance, hot_variance) < 0.):
        raise ValueError("Check the donor enthalpies, total pressure and velocity variances")
    if not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError("Use a nonnegative integer refinement")
    if not callable(cooling):
        raise ValueError("Supply a function of gas enthalpy and density for the losses")

    # Keep the supplied donors. Almost coincident knots can map to
    # identical excess enthalpies after adding the random contribution.
    keep = (h-cold > 1.e-12*abs(cold)) & (abs(h-hot) > 1.e-12*abs(hot))
    gas = np.sort(np.r_[cold, h[keep], hot])
    if refine:
        parts = np.linspace(gas[:-1], gas[1:], refine+2, axis=1)
        gas = np.unique(parts)
    if logT is not None:
        if np.shape(logT) != h.shape or not np.isfinite(logT).all():
            raise ValueError("Supply log10 temperature on the gas enthalpy table")
        logT = np.interp(gas, h, logT)
    # A donor can lie just below an omitted knot. Use the slope of
    # the bin containing the midpoint of each retained interval.
    middle = gas[:-1]+.5*np.diff(gas)
    i = np.searchsorted(h, middle, side="right").clip(1, len(h)-1)-1
    slopes = (np.diff(t)/np.diff(h))[i]
    theta = np.interp(gas, h, t)
    if theta[0] <= 0. or np.any(slopes <= 0.) or np.any(slopes > .4*(1.+1.e-10)):
        raise ValueError("Require positive rising theta and nondecreasing binding energy")

    j = np.searchsorted(gas, hot)
    share = _share(theta[:j+1], slopes[:j], cold_variance, hot_variance)
    variance = _variance(theta, slopes, cold_variance, share)
    if not np.isclose(variance[j], hot_variance, rtol=2.e-11, atol=0.):
        raise ValueError("Could not match the wind velocity variance")
    variance[j] = hot_variance
    rho = pressure/(theta+variance)
    b = gas-cold+CP*(variance-cold_variance)
    if np.any(np.diff(b) <= 0.) or not np.isfinite([rho, variance, b]).all():
        raise ValueError("Could not resolve the supported thermal table")
    loss = _loss(cooling, gas, rho)
    return Isobar(pressure, share, b[j], CP*(hot_variance-cold_variance),
                  b, gas, rho, variance, loss, logT, slopes, cooling)
