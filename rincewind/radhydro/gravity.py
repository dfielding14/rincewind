"""Gravity estimates for concentric cloud layers of uniform density."""

import jax.numpy as jnp
import numpy as np

G = 6.6743e-8   # cm³ g⁻¹ s⁻²


def binding(mass, radius, xp=np):
    """Positive binding energy [erg] of layers with mass [g] and outer radius [cm].

    Factor the integral of G M(<r) dm/r so even thin shells are accurate.
    """
    inner = xp.pad(radius[..., :-1], [(0, 0)]*(radius.ndim-1) + [(1, 0)])
    radius = xp.where(radius > 0., radius, 1.)
    x = inner/radius
    d = 1.+x*(1.+x)
    inside = xp.cumsum(mass, axis=-1) - mass
    cross = inside*(1.+x)/(2.*d)
    layer = mass*(2.+x*(4.+x*(6.+3.*x)))/(10.*d**2)
    return 3.*G*xp.sum(mass*(cross+layer)/radius, axis=-1)


def separation(mass, number, volume, weights, area, half, mode):
    """Work [erg/g] to separate a group at its current density profile.

    area is the cube root of the daughter count and half the distance
    at half exposure in units of the parent radius. See family-breakup.md.
    """
    count = jnp.where(number > 0., number, 1.)
    edge = jnp.cbrt((.75/jnp.pi)*volume.cumsum(-1)/count[..., None])
    weights = jnp.asarray(weights)
    mutual = 1.-area**-2
    cost = mutual*(mass/count)*binding(weights, edge, jnp)
    if mode == "stretch":
        # Transverse second moment of the centers in units of R².
        # Subtract the moment inside each homologous daughter.
        r = edge/jnp.where(edge[..., -1:] > 0., edge[..., -1:], 1.)
        x = jnp.pad(r[..., :-1], [(0, 0)]*(r.ndim-1) + [(1, 0)])
        x = x/jnp.where(r > 0., r, 1.)
        layer = .4*r**2*(1.+x**3*(1.+x)/(1.+x+x**2))
        moment = mutual*(weights*layer).sum(-1)
        t = half/jnp.sqrt(jnp.where(moment > 0., moment, 1.))
        cost *= 1.-jnp.arctan(t)/t
    return cost
