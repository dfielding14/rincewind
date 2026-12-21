"""Steady spherical cooling inflow through a regular sonic point."""

from collections import namedtuple
from functools import lru_cache

import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .physics import GAMMA as g, potential
from .radial import volumes


Reservoir = namedtuple("Reservoir", "inner outer balance thermal")


def reservoir(profile, x, q, vc, mdot, cooling, *, stationary):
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
            full = volumes(x)*q[:, 0]**2*cooling.rate_at(q[:, 2]/q[:, 0], np)
            hot = q[:, 2] > (1+1.e-12)*cooling.t[0]*q[:, 0]
            thermal = luminosity, jnp.where(hot, luminosity/full, 1.)
    return Reservoir(face[0], face[-1], balance, thermal)


# The dimensionless driver uses the same solution to normalize the wind and initialize the gas.
@lru_cache(maxsize=1)
def sonic_flow(rin, rout, vc, sonic, cooling):
    """Shoot for zero Bernoulli parameter at rout. Return (profile, K, inward mass rate)."""
    if not (0 < sonic < rout and 0 < vc < np.inf and cooling is not None and cooling.t[0] < (g-1)*vc**2/g):
        raise ValueError("Need 0 < sonic < rout, positive vc and a cutoff below the outer temperature")
    # x = ln(r/Rsonic), w = u^2/vcirc^2, a = cs^2/vcirc^2.
    xmin, xmax = np.log(np.array([rin, rout])/sonic)
    floor = cooling.t[0]/vc**2
    eps = min(1.e-5, xmax/10)

    def launch(a):
        temp = a*vc**2/g
        rate = cooling.rate_at(temp, np)
        alpha = cooling.slope[np.clip(np.searchsorted(cooling.t, temp)-1, 0, len(cooling.slope)-1)]
        q = 2*a-1
        # l'Hopital's rule for y = d ln u/dx at w = a. Take the accreting root.
        b = g*q/a - 2*(g-1)
        d = 2-alpha*q/a
        coef = (g-1)*d-b-2*q/a
        disc = coef**2 + 4*(g+1)*(b*d+q/a)
        if disc <= 0:
            raise ValueError("No regular accreting sonic slope for this cooling law")
        y = (-coef-np.sqrt(disc))/(2*(g+1))
        return a*q/rate, np.array([2*y, b-(g-1)*y])

    def integrate(a0, end, dense=False):
        k, slope = launch(a0)
        dx = np.copysign(eps, end)

        def rhs(x, state):
            w, a = state
            q = k*np.exp(-x)/w * cooling.rate_at(a*vc**2/g, np)
            y = (2*a-1-q)/(w-a)
            return 2*w*y, g*q-a*(g-1)*(2+y)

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

    # Bracket the hot accreting branch for the tested power laws.
    a0 = brentq(bernoulli, .75, .855, xtol=1.e-14)
    if abs(bernoulli(a0)) > 1.e-6:
        raise ValueError("Could not match the outer Bernoulli condition")
    k, slope = launch(a0)
    mdot = 4*np.pi*sonic*vc**4*k/(g-1)
    scale = np.sqrt(mdot*vc**2/(4*np.pi*cooling(2*vc**2/3)))
    outer = integrate(a0, xmax, True)
    inner = integrate(a0, min(xmin, -eps*2), True)
    xc = inner.t[-1]
    if inner.status:
        if not np.isclose(inner.y[1, -1], g*floor):
            raise ValueError("Supersonic inflow did not reach rin or the cooling cutoff")
        # At the cutoff, compression supplies the heat that can still be radiated.
        # Integrate the isothermal momentum equation, retaining the inflow inertia.
        cold = solve_ivp(lambda x, w: 2*w*(2*floor-1)/(w-floor), (xc, xmin),
                         inner.y[:1, -1], dense_output=True, rtol=1.e-10, atol=1.e-13)

    def profile(r):
        x = np.log(np.asarray(r)/sonic)
        hot = np.where(x >= 0, outer.sol(np.maximum(x, eps)),
                       inner.sol(np.clip(x, xc, -eps)))
        w, a = np.where(abs(x) < eps, a0*np.exp(np.multiply.outer(slope, x)), hot)
        if inner.status:
            w = np.where(x < xc, cold.sol(np.minimum(x, xc))[0], w)
            a = np.where(x < xc, g*floor, a)
        u = vc*np.sqrt(w)
        rho = mdot/(4*np.pi*np.asarray(r)**2*u)
        return np.stack((rho, -u, rho*a*vc**2/g), axis=-1)

    return profile, scale, mdot
