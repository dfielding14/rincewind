"""Couple a population of clouds to the turbulent energy of the hot gas."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp

from .cascade import speed


@dataclass(frozen=True)
class Wake:
    """Illustrative closure for kinetic energy storage and interface stirring.

    fraction partitions the available hot-phase kinetic losses into eddies.
    entrainment multiplies the rms eddy speed at the cloud radius. length
    is the injection scale in cloud radii. Set shed_fraction to override
    fraction for the kinetic loss on shedding. All are dimensionless.
    """

    fraction: float = .5
    entrainment: float = .5
    length: float = 1.
    shed_fraction: float | None = None

    def __post_init__(self):
        if not 0. <= self.fraction <= 1.:
            raise ValueError("fraction must lie between 0 and 1")
        if self.shed_fraction is not None and not 0. <= self.shed_fraction <= 1.:
            raise ValueError("shed_fraction must lie between 0 and 1")
        if not isfinite(self.entrainment) or self.entrainment < 0.:
            raise ValueError("entrainment must be finite and nonnegative")
        if not isfinite(self.length) or self.length <= 0.:
            raise ValueError("length must be finite and positive")

    def mixing(self, radius, shear_rate, k, length):
        """Inverse mixing time [s⁻¹] with k [erg/g] and both lengths [cm]."""
        if self.entrainment == 0.:
            return shear_rate
        stirred = self.entrainment*speed(k, length, radius)
        rate = stirred/jnp.where(radius > 0., radius, 1.)
        return jnp.hypot(shear_rate, rate)

    def energy(self, slip, loss, drag):
        """Part of the kinetic losses [erg] to withhold from prompt heating."""
        shed = .5*loss*slip**2
        ram = drag*slip
        # A nearly comoving class can reverse slip due to the other classes.
        available = jnp.maximum(ram+shed, 0.)
        if self.shed_fraction is None:
            return self.fraction*available
        return jnp.clip(self.fraction*ram + self.shed_fraction*shed, 0., available)

    def source(self, radius, slip, loss, drag):
        """Return the (K, K L) part of the hot energy gain [erg, erg cm].

        Use shed mass [g], signed impulse on the clouds [g cm/s] and
        the energy-conserving donor slip [cm/s]. Class and cell axes are
        preserved. Sum over classes once. The same formula applies to
        rates and forces to give a source per second.
        """
        stored = self.energy(slip, loss, drag)
        stored, radius = jnp.broadcast_arrays(stored, radius)
        return jnp.stack((stored, stored*self.length*radius), axis=-1)
