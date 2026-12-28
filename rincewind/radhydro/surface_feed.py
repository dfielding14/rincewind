"""Supply moving mixtures of wind and cloud gas through a spherical surface."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .. import cascade
from ..physics import GAMMA


def _coupling(ratios, cold_per_hot):
    """Fraction of the incoming wind momentum given to peeled cloud gas."""
    hot, cold = ratios.weights(cold_per_hot.ndim)
    mass = cold*cold_per_hot
    return jnp.sum(hot*(mass/jnp.where(mass+hot > 0., mass+hot, 1.)), axis=0)


def _angles(mach2, annuli):
    """Cosines and fractions of a sphere. Path 0 covers the sheltered area."""
    if annuli == 1:
        return jnp.zeros_like(mach2)[None], jnp.ones_like(mach2)[None]
    rim = 1./jnp.sqrt(jnp.maximum(1., mach2))
    x, w = np.polynomial.legendre.leggauss(annuli-1)
    shape = (-1,)+(1,)*rim.ndim
    # Sample sqrt(1-mu) to resolve the rapidly falling tangential
    # slip near the nose. One direct patch uses the exact mean cosine.
    y = .5*(1.+x)
    distance = .5 if annuli == 2 else y**2
    mu = 1.-(1.-rim[None])*np.reshape(distance, shape)
    area = .5*(1.-rim[None])*(w*y).reshape(shape)
    return (jnp.concatenate((jnp.zeros_like(mu[:1]), mu)),
            jnp.concatenate((.5*(1.+rim[None]), area)))


def _traction(mu, pressure, eddies):
    """Largest axial traction supported by normal pressure and bounded stress."""
    sine = jnp.sqrt(1.-mu*mu)
    # Only the stress can transfer tangential momentum. If pressure
    # cannot cover the normal load, the same stress must do both jobs.
    both = mu*pressure+jnp.sqrt(jnp.maximum(0., eddies**2-(sine*pressure)**2))
    tangent = eddies/jnp.where(sine > 0., sine, 1.)
    return jnp.where(mu*eddies < sine*pressure, tangent, both)


class Offer(NamedTuple):
    """Mean supply speeds [cm/s in wind density units] and fractions."""

    wind: jax.Array
    cloud: jax.Array
    direct: jax.Array       # wind from the directly exposed part only
    coupling: jax.Array     # fraction of wind momentum shared inside the packets
    tangential: jax.Array   # fraction of recoil heat available for stirring


@dataclass(frozen=True)
class SurfaceFeed:
    """Limit exchange by donor motions and the pressure on a cloud head.

    Set annuli=1 to test a wholly sheltered surface. Any larger value
    includes the head and an ambient wake. The stress is at most
    correlation times the smaller turbulent pressure of the two donors.
    """

    correlation: float = .15
    annuli: int = 5

    def __post_init__(self):
        if not 0. <= self.correlation <= 1.:
            raise ValueError("Choose a stress correlation in [0, 1]")
        if not isinstance(self.annuli, int) or self.annuli < 1:
            raise ValueError("Use at least one annulus")

    def support(self, mass, enthalpy, KL, axial):
        """Variance present along every direction and the fastest wave speed²."""
        variance = (GAMMA-1.)*cascade.energy(KL)/mass
        sound = (GAMMA-1.)*enthalpy
        if axial is not None:
            wake = KL[:, 2]/mass
            x, y = 2.*wake*axial, wake*(1.-axial)
            variance = (GAMMA-1.)*KL[:, 0]/mass+jnp.minimum(x, y)
            # The compressive stress of a directional wake has exponent 3.
            sound += 3.*jnp.maximum(x, y)-GAMMA*(GAMMA-1.)*wake
        return variance, sound

    def offer(self, clouds, ratios, chi, cs2, slip, hot, cold, speed):
        """Limit both donors by the same factor without changing their ratios.

        chi is cloud/wind density. cs2 is the squared wind sound speed.
        hot and cold are 1D variances. speed is the usual mixing speed.
        Multiply the returned speeds by the wind density and cloud area.
        """
        u = jnp.abs(slip)
        mu, area = _angles(u**2/cs2, self.annuli)
        ratio = jnp.sqrt(chi)*(clouds.f_mix/clouds.f_cool)
        coupling = _coupling(ratios, ratio)
        eddies = self.correlation*jnp.minimum(hot, chi*cold)
        pressure = (2./(GAMMA+1.))*jnp.maximum(0., (mu*u)**2-cs2)
        traction = _traction(mu, pressure, eddies)

        # Reserve enough of the intercepted momentum for ordinary drag.
        # Ambient gas enters from the sides, outside the projected head.
        direct = (1.-.5*clouds.c_drag)*u*mu
        supply = jnp.where(mu > 0., direct, jnp.sqrt(hot))
        available = jnp.minimum(clouds.f_cool*speed, chi*jnp.sqrt(cold)/ratio)
        demand = u*coupling
        limit = traction/jnp.where(demand > 0., demand, 1.)
        admitted = jnp.minimum(supply, available)
        admitted = jnp.where(demand > 0., jnp.minimum(admitted, limit), admitted)
        flux = area*admitted
        total = flux.sum(0)
        # The composition of each mixture is the same at every angle.
        # Its kinetic energy loss therefore has the same angular weights.
        tangent = (flux*(1.-mu**2)).sum(0)/jnp.where(total > 0., total, 1.)
        return Offer(total, total*ratio, flux[1:].sum(0), coupling, tangent)
