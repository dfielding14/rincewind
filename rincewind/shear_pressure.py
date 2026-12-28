"""Can random motions supporting a steady shear layer carry its fluxes?

This diagnostic leaves the wind unchanged. See docs/shear-pressure.md.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

from . import shear

CP = 2.5  # specific random enthalpy per one-dimensional velocity variance


@dataclass(frozen=True)
class Profile:
    """Pointwise tests on layer.fraction, including both edge limits.

    layer.enthalpy includes the added random enthalpy. Use gas_enthalpy
    to look up temperature. A necessary test is covariance <= variance,
    surface wind label >= tracer_min, and dissipation >= 0 everywhere.
    """

    layer: shear.Layer
    gas_enthalpy: np.ndarray
    density: np.ndarray
    variance: np.ndarray       # each diagonal of the velocity covariance
    covariance: np.ndarray     # magnitude required by tangential momentum
    tracer_min: np.ndarray     # minimum wind label at the cloud
    dissipation: np.ndarray    # signed specific energy per unit Y
    dy: np.ndarray             # quadrature weights in Y
    checks: dict | None = None  # local budgets when taken from a wind

    @property
    def random_pressure(self):
        return self.density * self.variance


def _state(h, r, power, cold, A, pressure, variance, cooling):
    """Tabulated gas properties as a function of shear and excess enthalpy."""
    def state(y, x, g):
        q = g*(1.-y)*x
        gas = np.clip(cold+A*(x-q), h[0], h[-1])
        r0 = np.interp(gas, h, r)
        extra = A*np.maximum(0., q)/CP
        rho = r0/(1.+r0*extra/pressure)
        if cooling is None:
            L = np.interp(gas, h, power)*(rho/r0)**2
        else:
            L = np.broadcast_to(cooling(gas, rho), y.shape)
            if not np.all(np.isfinite(L) & (L >= 0.)):
                raise ValueError("Supply finite nonnegative cooling")
        return gas, rho, variance+extra, L
    return state


def _split(edges, f, levels):
    """Insert the crossings of given levels by a continuous function."""
    bins = np.searchsorted(levels, f(edges))
    cuts = []
    for i in np.flatnonzero(np.diff(bins)):
        a, b = sorted(bins[i:i+2])
        for knot in levels[a:b]:
            cuts.append(brentq(lambda y: f(y)-knot, edges[i], edges[i+1], xtol=1.e-16))
    return np.unique(np.r_[edges, cuts])


def _quadrature(edges, gas, table):
    """Sample both limits of the pressure gradient at table crossings."""
    edges = _split(edges, gas, table)
    t, w = np.polynomial.legendre.leggauss(3)
    t = np.r_[0., .5*(1.+t), 1.]
    y = (1.-t)*edges[:-1, None] + t*edges[1:, None]
    dy = np.diff(edges)[:, None] * np.r_[0., .5*w, 0.]
    i = np.searchsorted(table, gas(y[:, 2])) - 1
    return y.ravel(), dy.ravel(), np.repeat(i.clip(0, len(table)-2), len(t))


def _continue(ode, ends, grid, guess, strength, step, tol):
    """Predict the next profile from the last two. Retry large jumps."""
    g = last = 0.
    tangent, scale = 0., [1.]
    while True:
        trial = guess + (g-last)*tangent
        sol = solve_bvp(lambda t, z, p: ode(t, z, p, g), ends, grid, trial,
                        p=scale, tol=tol, max_nodes=14000)
        profile = sol.sol(grid)
        jump = np.max(abs(profile[0]-trial[0]))
        if (sol.success and sol.p[0] > 0. and sol.y[0].min() >= -tol
                and jump < .2*guess[0].max()):
            if g == 0. and not np.allclose([sol.p[0], profile[1, -1]], [1., guess[1, -1]],
                                           rtol=10.*tol, atol=10.*tol):
                raise ValueError("Did not recover the selected ordinary branch")
            if g == strength:
                return sol
            if g > last:
                tangent = (profile-guess)/(g-last)
            last, guess, scale = g, profile, sol.p
        else:
            step = .5*(g-last)
            if step < .002:
                raise ValueError(f"Unresolved steady layer at strength {g:g}")
        g = min(strength, last+step)


def layer(enthalpy, density, loss, *, cold, hot, slip, pressure, variance,
          mass_flux, strength, to_cloud=0., cooling=None, branch=0, tol=1.e-5, refine=1):
    """Continue one shear.layers solution to additional random pressure.

    Tabulate density and volumetric loss at constant total pressure with
    a constant one-dimensional velocity variance. mass_flux is the inward
    mass rate per area. strength in [0, 1] sets the added specific enthalpy
    q = strength (1-Y) (h-cold). The additional variance is 2 q / 5.
    Use consistent units. Transport uses the default shear exponent of 1.

    Loss scales as density squared at fixed gas enthalpy. To override this
    approximation supply cooling(gas_enthalpy, density), a vectorized
    volumetric loss consistent with the original table. branch indexes the
    solutions before adding support. Raise refine to 2, 4, ... for a
    denser starting mesh and smaller steps in strength. Physical failures
    are returned for inspection. Unresolved solutions raise ValueError.
    """
    if not (np.isfinite([pressure, variance, mass_flux, strength, tol]).all()
            and pressure > 0. and variance >= 0. and mass_flux > 0.
            and 0. <= strength <= 1. and 0. < tol < 1.):
        raise ValueError("Check pressure, variance, mass_flux, strength and tol")
    if not isinstance(refine, (int, np.integer)) or refine < 1:
        raise ValueError("Use a positive integer refinement")
    paths = shear.layers(enthalpy, density, loss, cold=cold, hot=hot, slip=slip,
                         to_cloud=to_cloud, refine=1)
    if not isinstance(branch, (int, np.integer)) or not 0 <= branch < len(paths):
        raise ValueError("Choose a resolved ordinary branch")
    base = paths[branch]
    h, r, power = [np.asarray(x, float) for x in np.broadcast_arrays(enthalpy, density, loss)]
    if np.any(r * variance >= pressure):
        raise ValueError("The variance must leave positive thermal pressure")
    A = base.available
    shear_heat = slip**2 / A
    state = _state(h, r, power, cold, A, pressure, variance, cooling)

    # Resolve thin emission near the surface in t = log(1 + Y/s).
    # Evolve x/(s+Y) and dx/dY, where x = (h-cold)/A.
    s = min(1., CP*pressure/(A*np.interp(cold, h, r)))
    grid = np.linspace(0., np.log1p(1./s), 300*refine)
    y = s*np.expm1(grid)
    y[-1] = 1.
    knots = np.r_[0., base.fraction, 1.]
    gap = (hot-cold)/A
    x = np.r_[0., (base.enthalpy-cold)/A, gap]
    rate = base.light/(1.-base.fraction)
    d = to_cloud - shear_heat*knots + np.r_[0., np.cumsum(rate)-.5*rate, rate.sum()]
    guess = np.array([np.interp(y, knots, x)/(s+y), np.interp(y, knots, d)])

    def ode(t, z, p, g):
        y = s*np.expm1(t)
        L = state(y, (s+y)*z[0], g)[3]
        rate = p[0]*base.time*L/(A*base.hot_density)
        return np.array([z[1]-z[0], (s+y)*(rate-shear_heat)])

    def ends(a, b, p):
        return a[0], a[1]-to_cloud, (1.+s)*b[0]-gap

    g = strength
    step = (.05 if len(paths) > 1 else .15)/refine
    sol = _continue(ode, ends, grid, guess, g, step, tol)

    def gas(y):
        x = (s+y)*sol.sol(np.log1p(y/s))[0]
        e = cold+A*(1.-g*(1.-y))*x
        return np.where(y == 0., cold, np.where(y == 1., hot, e))

    def slope(y, a):
        z, d = sol.sol(np.log1p(y/s))
        return (1.-a*(1.-y))*d + a*(s+y)*z

    edges = s*np.expm1(sol.x)
    edges[-1] = 1.
    for a in (0., g):
        edges = _split(edges, lambda y: slope(y, a), [0.])
    y, dy, i = _quadrature(edges, gas, h)
    z, d = sol.sol(np.log1p(y/s))
    if np.any(z < -tol) or np.any((s+y)*z > y*(1.-.5*shear_heat*y)+tol):
        raise ValueError("Enthalpy outside the allowed range")
    x = np.maximum(0., (s+y)*z)
    x[0], x[-1] = 0., gap
    thermal, rho, sigma2, L = state(y, x, g)
    time = sol.p[0]*base.time
    rate = time*L/(A*base.hot_density)
    volume = dy*(1.-y)*time/base.hot_density
    light = dy*(1.-y)*rate
    moment = dy@(y*rate)
    if (abs(light.sum()/(1.-to_cloud)-1.) > 10.*tol or
            abs(d[-1] - (1.-shear_heat+moment)) > 10.*tol*(1.+moment)):
        raise ValueError("Could not close the layer energy budget")
    total = cold+A*x
    front = shear.Layer(y, total, light, volume*rho, volume, A, total.max(), time,
                        base.thin_time, base.hot_density, moment/(1.-to_cloud),
                        to_cloud=to_cloud)

    dq = g*A*((1.-y)*d-x)
    ddq = g*A*((1.-y)*(rate-shear_heat)-2.*d)
    r0 = np.interp(thermal, h, r)
    dr0 = (np.diff(r)/np.diff(h))[i]*(A*d-dq)
    dlogrho = rho*(dr0/r0**2-dq/(CP*pressure))
    work = dq/CP + sigma2*dlogrho
    dissipation = (1.-y)*(slip**2+ddq) - work

    return _profile(front, thermal, rho, sigma2, dissipation, dy, slip, mass_flux)


def _profile(front, thermal, rho, sigma2, dissipation, dy, slip, mass_flux):
    """Covariances needed for the momentum and material currents."""
    y = front.fraction
    speed = mass_flux/rho
    covariance = speed*abs(slip)*(1.-y)
    need = np.maximum(0., (1.-y)*speed**2-y*sigma2)
    tracer = np.divide(need, (1.-y)*(speed**2+sigma2), out=np.zeros_like(y), where=y < 1.)
    return Profile(front, thermal, rho, sigma2, covariance, tracer, dissipation, dy)
