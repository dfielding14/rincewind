"""Spherical NFW and Hernquist gravity for a truncated halo."""

from dataclasses import dataclass

import numpy as np

from study.halo_scales import Halo


def _nfw(y):
    return np.log1p(y) - y/(1+y)


@dataclass(frozen=True)
class NFWStars:
    """Allocate part of the halo mass to stars and the rest to an extended halo.

    Both mass profiles truncate at R200c. stellar_fraction is the fraction
    of M200c inside R200c in stars. half_mass_ratio is the 3D stellar
    half-mass radius in units of R200c. The extended NFW component includes
    gas already counted in the gravity. Input radii are in cm.
    """

    halo: Halo
    concentration: float = 8.36
    stellar_fraction: float = .03
    half_mass_ratio: float = .015

    def __post_init__(self):
        if not (0. < self.concentration < np.inf and 0. <= self.stellar_fraction < 1.
                and 0. < self.half_mass_ratio < 1/np.sqrt(2.)):
            raise ValueError("Invalid concentration, stellar fraction or half-mass radius")

    @property
    def scale_ratio(self):
        """Hernquist scale radius in units of R200c, including the truncation."""
        x = self.half_mass_ratio
        return x*(np.sqrt(2.)-1)/(1-x*np.sqrt(2.))

    def _radius(self, r):
        x = np.asarray(r) / self.halo.r200
        if not np.all(np.isfinite(x) & (x > 0.)):
            raise ValueError("Need positive finite radii in cm")
        return x

    def mass_fractions(self, r):
        """Enclosed (extended, stellar) masses in units of M200c."""
        x = np.minimum(self._radius(r), 1.)
        c, b, f = self.concentration, self.scale_ratio, self.stellar_fraction
        return (1-f)*_nfw(c*x)/_nfw(c), f*(x*(1+b)/(x+b))**2

    def mass_slopes(self, r):
        """Extended and stellar dM/dr in units of M200c/R200c, from inside."""
        x = self._radius(r)
        c, b, f = self.concentration, self.scale_ratio, self.stellar_fraction
        extended = (1-f)*c**2*x/((1+c*x)**2*_nfw(c))
        stars = 2*f*(1+b)**2*b*x/(x+b)**3
        return np.where(x <= 1., extended, 0.), np.where(x <= 1., stars, 0.)

    def potential(self, r):
        """Potential [cm²/s²] with zero at infinity."""
        x = self._radius(r)
        c, b, f = self.concentration, self.scale_ratio, self.stellar_fraction
        extended = (1-f)*(np.log1p(c*x)/x - np.log1p(c))/_nfw(c)
        stellar = f*(1+b)*(1-x)/(x+b)
        return self.halo.v200**2*np.where(x <= 1., -1.-extended-stellar, -1./x)

    def speed2(self, r):
        """Circular speed squared [cm²/s²]."""
        return sum(self.mass_fractions(r))*self.halo.v200**2*self.halo.r200/np.asarray(r)

    def speed2_slope(self, r):
        """Derivative of squared circular speed with respect to ln r [cm²/s²]."""
        return sum(self.mass_slopes(r))*self.halo.v200**2 - self.speed2(r)
