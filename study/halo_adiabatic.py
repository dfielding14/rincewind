"""Steady, loss-free inflow inside a spherical halo with constant circular speed."""

import numpy as np
from scipy.optimize import brentq


class AdiabaticInflow:
    """Continue a subsonic outer state inward at fixed mass flux, K and B.

    Take gamma = 5/3, K = P/rho**gamma and
    Phi(r) = vc**2 * (ln(r/rout) - 1). Supply (rho, v, P) at rout,
    with inward velocity v < 0. Use consistent units, e.g. cgs.
    The branch ends at Mach 1 at rmin and cannot pass through it.
    """

    def __init__(self, rout, vc, outer):
        rho, v, p = np.asarray(outer, float)
        if not (0 < rout < np.inf and 0 < vc < np.inf
                and 0 < rho < np.inf and 0 < p < np.inf):
            raise ValueError("Need positive finite radius, speed, density and pressure")
        cs2 = (5/3)*p/rho
        if not -np.sqrt(cs2) < v < 0:
            raise ValueError("Need subsonic inflow at the halo edge")
        self.vc = float(vc)
        self.rout = float(rout)
        self.entropy = p/rho**(5/3)
        self.mdot = 4*np.pi*rout**2*rho*(-v)
        self.bernoulli = .5*v**2 + 1.5*cs2 - vc**2

        # At fixed mdot and K the minimum of B - Phi occurs at Mach 1.
        # There u² = cs² = D/r. Thus a state requires r(B - Phi) >= 2D.
        self.D = rout*cs2*np.sqrt(-v/np.sqrt(cs2))
        self._energy = (.5*v**2 + 1.5*cs2)/vc**2
        q = min(2*self.D/(rout*vc**2), self._energy)

        def excess(x):
            return x*(self._energy - np.log(x)) - q if x > 0 else -q

        # Choose the inner root even if B < 0 and the maximum is inside rout.
        peak = np.exp(min(0., self._energy - 1))
        self.rmin = rout*brentq(excess, 0., peak, xtol=np.finfo(float).tiny)

    def _radius(self, r):
        r = np.asarray(r, float)
        if not np.all((0 < r) & (r <= self.rout)):
            raise ValueError("Radius must lie inside the halo")
        return r

    def bernoulli_min(self, r):
        """Minimum specific energy B at r given the outer mass flux and K."""
        r = self._radius(r)
        return self.vc**2*(np.log(r/self.rout) - 1) + 2*self.D/r

    def mdot_max(self, r):
        """Largest inward mass rate at r given the outer B and K."""
        r = self._radius(r)
        available = self.vc**2*(self._energy - np.log(r/self.rout))
        return np.pi*(r*available)**2/((5/3)*self.entropy)**1.5

    def __call__(self, r):
        """Return density, signed velocity and pressure on the last axis."""
        r = self._radius(r)
        if np.any(r < self.rmin):
            raise ValueError("No steady adiabatic inflow below rmin")
        available = self.vc**2*(self._energy - np.log(r/self.rout))
        ratio = np.where(r == self.rmin, 1., 2*self.D/(r*available))

        # 4 sqrt(Mach)/(3 + Mach²) increases from 0 to 1 on this branch.
        def mach(y):
            return brentq(lambda s: 4*s/(3+s**4) - min(y, 1.), 0., 1.,
                          xtol=np.finfo(float).tiny)**2

        m = np.array([mach(y) for y in ratio.flat]).reshape(r.shape)
        cs2 = 2*available/(3 + m*m)
        rho = (cs2/((5/3)*self.entropy))**1.5
        return np.stack((rho, -m*np.sqrt(cs2), .6*rho*cs2), axis=-1)
