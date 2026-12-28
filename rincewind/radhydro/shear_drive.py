"""Energy and stress carried by random motions in a cooling interface."""

from dataclasses import dataclass
from math import isfinite

import jax.numpy as jnp

from ..physics import GAMMA

CP = GAMMA/(GAMMA-1.)


def limit_circulation(flux, density, variance, marker):
    """Bound uptake per area, counting both crossings of resident gas."""
    factor = (4.+marker)*(1.-marker)
    rms = jnp.sqrt(variance/jnp.where(marker < 1., factor, 1.))
    return jnp.where(marker < 1., jnp.minimum(flux, density*rms*marker), flux)


@dataclass(frozen=True)
class ShearDrive:
    """Trial solution with shear-generated pressure and a bounded uptake rate.

    strength limits the fraction of excess enthalpy in random motion.
    correlation limits the normal-tangential velocity correlation.
    width is the maximum estimated layer depth in surviving head radii.
    """

    strength: float = .25
    correlation: float = .15
    width: float = .5

    def __post_init__(self):
        if not 0. < self.strength < 1. or not 0. < self.correlation <= 1.:
            raise ValueError("Choose strength in (0, 1) and correlation in (0, 1]")
        if not isfinite(self.width) or self.width <= 0.:
            raise ValueError("The maximum layer width must be positive")

    def fraction(self, cold, hot, slip, variance):
        """Amplitude g in q = g (1-Y) (h-h_c) for wind fraction Y."""
        kinetic = .5*slip**2
        available = jnp.maximum(hot-cold, 0.) + kinetic
        k = kinetic/jnp.where(available > 0., available, 1.)
        # Reserve power for dissipation on the rising side of the layer.
        limit = jnp.minimum(self.strength, k/(1.5+k))
        return jnp.minimum(limit, variance/(cold/CP+variance))

    def flux(self, pressure, variance, cold, hot, slip, marker, radius, inverse):
        """Maximum incoming mass flux per contact area [g/cm²/s]."""
        start = variance+cold/CP
        excess = (jnp.maximum(hot-cold, 0.)+.5*slip**2)/CP
        g = self.fraction(cold, hot, slip, variance)
        support = jnp.maximum(g, variance/(start+excess))
        # Also require that D / sigma fits within the layer width.
        recycled = (1.-marker)/jnp.where(marker > 0., marker, 1.)
        demand = jnp.maximum(excess, start*recycled)
        demand = jnp.maximum(demand, 4.*(start + (27./256.)*excess))
        flux = pressure*jnp.sqrt(support/demand)
        # Wind crosses inwards once. If resident gas circulates at jr
        # in each direction, its total unsigned flux is 2jr.
        flux = limit_circulation(flux, pressure/start, variance, marker)
        stress = self.correlation*support*pressure
        shear = stress/jnp.where(slip != 0., jnp.abs(slip), 1.)
        flux = jnp.where(slip == 0., flux, jnp.minimum(shear, flux))
        # The layer depth is j*tau/(2*rho_hot) at exponent one.
        density = pressure/(jnp.maximum(cold, hot)/CP+variance)
        span = 2.*self.width*radius*density*inverse
        return jnp.where((hot > cold) & (marker > 0.), jnp.minimum(flux, span), 0.)
