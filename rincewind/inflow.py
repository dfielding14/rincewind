"""Steady cooling inflow through a regular sonic point in a radial flow tube."""

from collections import namedtuple
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .physics import GAMMA as g, potential
from .radial import volumes


Reservoir = namedtuple("Reservoir", "inner outer balance thermal")


def reservoir(profile, x, q, vc, mdot, cooling, *, stationary, geometry=None):
    """Open boundary states and, on a fixed grid, the steady shell integrals."""
    face = profile(np.asarray(x))
    balance = thermal = None
    if stationary:
        balance = jnp.asarray(q), jnp.asarray(face)
        if len(cooling.slope) == 1:
            # Integrated steady luminosity is Mdot times the Bernoulli difference.
            # This also accounts for cells that straddle the cooling cutoff.
            rho, v, p = face.T
            bernoulli = .5*v*v + g/(g-1)*p/rho + potential(x, vc, x[-1])
            luminosity = mdot*jnp.diff(bernoulli)
            full = volumes(x, geometry)*q[:, 0]**2*cooling.rate_at(q[:, 2]/q[:, 0], np)
            hot = q[:, 2] > (1+1.e-12)*cooling.cutoff*q[:, 0]
            thermal = luminosity, jnp.where(hot, luminosity/full, 1.)
    return Reservoir(face[0], face[-1], balance, thermal)


# The dimensionless driver uses the same solution to normalize the wind and initialize the gas.
@lru_cache(maxsize=1)
def sonic_flow(rin, rout, vc, sonic, cooling, *, geometry=None):
    """Shoot for zero Bernoulli parameter at rout. Return the profile and inward mass rate."""
    if not (0 < sonic < rout and 0 < vc < np.inf and cooling is not None and cooling.cutoff < (g-1)*vc**2/g):
        raise ValueError("Need 0 < sonic < rout, positive vc and a cutoff below the outer temperature")
    # x = ln(r/Rsonic), w = u^2/vcirc^2, a = cs^2/vcirc^2.
    xmin, xmax = np.log(np.array([rin, rout])/sonic)
    floor = cooling.cutoff/vc**2
    eps = min(1.e-5, xmax/10)
    # h = d ln A / d ln r, j = dh / d ln r. A kink at the critical
    # point would give incompatible regularity conditions on its two sides.
    h, j = 2., 0.
    if geometry is not None:
        joins = getattr(geometry, "knots", [geometry.R])
        distance = np.min(np.abs(np.log(np.asarray(joins)/sonic)))
        if distance == 0 and getattr(geometry, "factor", None) != 1.:
            raise ValueError("Place the sonic point away from joins in the area slope or curvature")
        h = float(geometry.dlog_area(sonic))
        j = float(geometry.d2log_area(sonic))
        if h <= 0:
            raise ValueError("A cooling sonic point requires increasing cross-sectional area")
        area_s = float(geometry.area(sonic))
        if distance > 0:
            eps = min(eps, distance*.1)

    def launch(a):
        temp = a*vc**2/g
        rate = cooling.rate_at(temp, np)
        alpha = cooling.slope[np.clip(np.searchsorted(cooling.T, temp)-1, 0, len(cooling.slope)-1)]
        q = h*a-1
        # l'Hopital's rule for y = d ln u/dx at w = a. Take the accreting root.
        b = g*q/a - h*(g-1)
        d = h-alpha*q/a
        coef = (g-1)*d-b-2*q/a
        disc = coef**2 + 4*(g+1)*(b*d+(h-1)*q/a+j)
        if disc <= 0:
            raise ValueError("No regular accreting sonic slope for this cooling law")
        y = (-coef-np.sqrt(disc))/(2*(g+1))
        if geometry is not None and (g+1)*y >= b:
            raise ValueError("No regular accreting sonic slope for this tube")
        return a*q/rate, np.array([2*y, b-(g-1)*y])

    def integrate(a0, end, dense=False):
        k, slope = launch(a0)
        dx = np.copysign(eps, end)

        def rhs(x, state):
            w, a = state
            if geometry is None:
                slope_A, dilution = 2., np.exp(-x)
            else:
                r = sonic*np.exp(x)
                slope_A = geometry.dlog_area(r)
                dilution = np.exp(x)*area_s/geometry.area(r)
            q = k*dilution/w * cooling.rate_at(a*vc**2/g, np)
            y = (slope_A*a-1-q)/(w-a)
            return 2*w*y, g*q-a*(g-1)*(slope_A+y)

        def stop(x, state):
            w, a = state
            return min(a-g*floor, 3-a, abs(w-a)-.05*eps)
        stop.terminal = True
        return solve_ivp(rhs, (dx, end), a0*np.exp(dx*slope), method="DOP853",
                         rtol=2.e-10, atol=2.e-13, max_step=.1, events=stop, dense_output=dense)

    def bernoulli(a0):
        sol = integrate(a0, xmax)
        w, a = sol.y[:, -1]
        if sol.status:
            return 1. if a > 2.99 else -1.
        return .5*w + a/(g-1) - 1

    # The spherical bracket can miss the physical branch in a tube.
    if geometry is None:
        a0 = brentq(bernoulli, .75, .855, xtol=1.e-14)
    else:
        a0 = _tube_sonic_temperature(bernoulli, launch, h, floor, xmax)
    if abs(bernoulli(a0)) > 1.e-6:
        raise ValueError("Could not match the outer Bernoulli condition")
    k, slope = launch(a0)
    mdot = (4*np.pi*sonic if geometry is None else area_s/sonic)*vc**4*k/(g-1)
    outer = integrate(a0, xmax, True)
    inner = integrate(a0, min(xmin, -eps*2), True)
    xc = inner.t[-1]
    if inner.status:
        if not np.isclose(inner.y[1, -1], g*floor):
            raise ValueError("Supersonic inflow did not reach rin or the cooling cutoff")
        # At the cutoff, compression supplies the heat that can still be radiated.
        # Integrate the isothermal momentum equation, retaining the inflow inertia.
        if geometry is None:
            cold = solve_ivp(lambda x, w: 2*w*(2*floor-1)/(w-floor), (xc, xmin),
                             inner.y[:1, -1], dense_output=True, rtol=1.e-10, atol=1.e-13)
        else:
            cold_speed = _cold_tube(geometry, sonic, floor, xc, xmin, inner.y[0, -1],
                                    mdot*cooling.rate[0]/vc**4)

    def profile(r):
        x = np.log(np.asarray(r)/sonic)
        hot = np.where(x >= 0, outer.sol(np.maximum(x, eps)),
                       inner.sol(np.clip(x, xc, -eps)))
        w, a = np.where(abs(x) < eps, a0*np.exp(np.multiply.outer(slope, x)), hot)
        if inner.status:
            xx = np.minimum(x, xc)
            w = np.where(x < xc, cold.sol(xx)[0] if geometry is None else cold_speed(xx), w)
            a = np.where(x < xc, g*floor, a)
        u = vc*np.sqrt(w)
        area = 4*np.pi*np.asarray(r)**2 if geometry is None else geometry.area(r)
        rho = mdot/(area*u)
        return np.stack((rho, -u, rho*a*vc**2/g), axis=-1)

    return profile, mdot


def _tube_sonic_temperature(bernoulli, launch, h, floor, xmax):
    """Find the hot branch near the spherical solution when more than one exists."""
    # Positive mass flux and B_s < B_out=0 bound the sonic temperature.
    low, high = max(1/h, g*floor), (1+xmax)/(.5+1/(g-1))
    def regular(a):
        try:
            launch(a)
            return True
        except ValueError:
            return False

    if low < high:
        # Refine the boundaries of the regular-slope intervals cheaply,
        # before integrating any of the full profiles. A root can sit very
        # close to a double root of the sonic slope quadratic.
        grid = np.linspace(low, high, 65)
        grid = np.unique(np.r_[grid, np.clip([.75, .8, .855], low, high)])
        ok = [low < a < high and regular(a) for a in grid]
        trials = list(grid[ok])
        for i in np.flatnonzero(np.diff(ok)):
            inside, outside = grid[i:i+2] if ok[i] else grid[i:i+2][::-1]
            for _ in range(24):
                mid = .5*(inside+outside)
                if regular(mid):
                    inside = mid
                else:
                    outside = mid
            trials.append(inside)
        values = {}
        for a in sorted(set(trials), key=lambda a: abs(a-.8)):
            values[a] = bernoulli(a)
            ordered = sorted(values)
            for left, right in zip(ordered, ordered[1:]):
                if values[left] <= 0 <= values[right] and all(
                        good or not left < t < right for t, good in zip(grid, ok)):
                    return brentq(bernoulli, left, right, xtol=1.e-14)
    raise ValueError("Could not bracket a regular hot accreting solution in this flow tube")


def _cold_tube(geometry, sonic, floor, xc, xmin, wc, cooling_power):
    """Solve w - floor ln(w) = const + 2 floor ln(A) - 2 ln(r) on the supersonic branch."""
    area_c = geometry.area(sonic*np.exp(xc))

    def speed(x):
        rhs = wc + 2*(xc-x + floor*np.log(geometry.area(sonic*np.exp(x))/area_c))
        w = np.maximum(wc, rhs)
        for _ in range(6):
            w = w - (w-rhs-floor*np.log(w/wc))/(1-floor/w)
        return w

    # Isothermal cooling can remove compressional heat, but cannot heat
    # expanding gas. Sample narrow flutes even on a coarse simulation grid.
    check = np.linspace(xmin, xc, 257)
    base = np.log(geometry.R/sonic)
    if xmin < base < xc:
        check = np.r_[check, base-1.e-12, base+1.e-12]
    if hasattr(geometry, "width"):
        r = geometry.center + geometry.width*np.linspace(-20., 20., 321)
        check = np.r_[check, np.clip(np.log(r[r > 0]/sonic), xmin, xc)]
    if hasattr(geometry, "knots"):
        r = geometry.knots
        samples = np.linspace(r[:-1], r[1:], 17).ravel()
        check = np.r_[check, np.clip(np.log(samples/sonic), xmin, xc)]
    w = speed(check)
    r = sonic*np.exp(check)
    required = floor*(geometry.dlog_area(r)*w-1)/(w-floor)
    if not np.all((w > floor) & (required >= 0.)):
        raise ValueError("The isothermal inflow would require heating in this flow tube")
    if np.any(required > cooling_power*r/(geometry.area(r)*w)):
        raise ValueError("Compression exceeds the available cooling at the temperature floor")
    return speed
