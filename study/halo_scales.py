"""Halo units and reference scales for spherical cooling flows.

Mass inputs are in solar masses. The returned scales are in cgs.
See docs/halo-scales.md for the cosmology and limits of the growth estimate.
"""

from dataclasses import dataclass

import numpy as np

G = 6.67430e-8
MSUN = 1.98847e33
KPC = 3.08567758149e21
YEAR = 3.15576e7
GYR = 1.e9 * YEAR
H0 = 67.4e5 / (1000 * KPC)
OMEGA_M = 0.315
OMEGA_B = 0.0493
OMEGA_L = 1. - OMEGA_M
FB = OMEGA_B / OMEGA_M


def cosmic_age(redshift):
    """Age in seconds in the flat matter and cosmological constant model."""
    z = np.asarray(redshift, float)
    if not np.all(np.isfinite(z) & (z >= 0.)):
        raise ValueError("Need finite nonnegative redshifts")
    x = np.sqrt(OMEGA_L / OMEGA_M) / (1. + z)**1.5
    return 2 * np.arcsinh(x) / (3 * H0 * np.sqrt(OMEGA_L))


def redshift_at(age):
    """Inverse of cosmic_age, through the present epoch."""
    t = np.asarray(age, float)
    if not np.all((t > 0.) & (t <= cosmic_age(0.) * (1. + 1.e-14))):
        raise ValueError("Need a positive age no later than today")
    x = np.sinh(1.5 * H0 * np.sqrt(OMEGA_L) * t)
    return np.maximum(0., np.cbrt(OMEGA_L / (OMEGA_M * x**2)) - 1.)


@dataclass(frozen=True)
class Halo:
    """Total mass within 200 times critical density in a flat cosmology."""

    mass_msun: float
    redshift: float = 0.

    def __post_init__(self):
        if not (0. < self.mass_msun < np.inf and 0. <= self.redshift < np.inf):
            raise ValueError("Need finite positive halo mass and nonnegative redshift")

    @property
    def mass(self):
        return self.mass_msun * MSUN

    @property
    def hubble(self):
        """H(z) in s^-1, neglecting radiation."""
        return H0 * np.sqrt(OMEGA_M * (1 + self.redshift)**3 + OMEGA_L)

    @property
    def r200(self):
        """Physical R200c in cm."""
        return np.cbrt(G * self.mass / (100 * self.hubble**2))

    @property
    def v200(self):
        """Circular speed at R200c in cm/s."""
        return 10 * self.hubble * self.r200

    @property
    def dynamical_time(self):
        """R200c / V200c in seconds."""
        return 0.1 / self.hubble

    @property
    def age(self):
        """Cosmic age in seconds for pressureless matter and a cosmological constant."""
        return cosmic_age(self.redshift)

    @property
    def baryon_rate(self):
        """Reference baryon supply in g/s from Fakhouri et al. (2010), eq. 2."""
        mean = 46.1 * (self.mass_msun / 1.e12)**1.1
        return FB * mean * (1 + 1.11 * self.redshift) * self.hubble / H0 * MSUN / YEAR

    @property
    def growth_time(self):
        """Mass divided by the reference mean halo growth rate, in seconds."""
        return FB * self.mass / self.baryon_rate

    def potential(self, r):
        """Potential [cm²/s²] of a singular isothermal sphere truncated at R200c."""
        x = np.asarray(r) / self.r200
        if not np.all(np.isfinite(x) & (x > 0.)):
            raise ValueError("Need positive finite radii in cm")
        return self.v200**2 * np.where(x <= 1., np.log(x) - 1., -1. / x)


def scaled_plasma(tables, metallicity):
    """Scale number abundances of elements heavier than He and omit charge exchange.

    Use metallicity=1 for the archive's original abundance pattern. All
    per-ion reaction and emission coefficients are unchanged. The plasma
    constructor renormalizes particle counts per gram to the new mixture.
    """
    from rincewind import radhydro

    if not 0. <= metallicity < np.inf:
        raise ValueError("Need finite nonnegative metallicity")
    data = {k: tables[k] for k in tables if not k.startswith("cx_")}
    abundance = np.array(data["abundance"], dtype=float, copy=True)
    abundance[np.asarray(data["Z"]) > 2] *= metallicity
    data["abundance"] = abundance
    return radhydro.plasma(data, data["emission"])
