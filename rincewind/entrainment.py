"""Turbulent enthalpy diffusion with a radiative entrainment bound."""

import jax.numpy as jnp

from .physics import GAMMA

CP = GAMMA/(GAMMA-1)


def heat_links(T, rho, speed, length, area, base, model, cooling=None):
    """Internal-face conductance, power bound, entrainment speed and Damköhler number.

    The caller supplies masked eddy speeds and the ordinary rho D links.
    See docs/entrainment.md for the assumptions behind this local model.
    """
    pressure = rho*T
    p = jnp.minimum(pressure[:-1], pressure[1:])
    da = jnp.zeros_like(speed)
    if cooling is not None:
        # Isobaric cooling time at a representative mixed temperature.
        # rate_at() alone would extend cooling below the table cutoff.
        tmix = jnp.sqrt(T[:-1]*T[1:])
        rate = jnp.where(tmix > cooling.cutoff, cooling.rate_at(tmix), 0.)
        inv_time = p*rate/(CP*tmix**2)
        turnover = length/jnp.where(speed > 0., speed, 1.)
        da = jnp.where(speed > 0., turnover*inv_time, 0.)

    # Weak and strong cooling scalings (Tan, Oh & Gronke 2021).
    root = jnp.sqrt(da)
    inflow = model.entrainment*speed*jnp.minimum(root, jnp.sqrt(root))
    sound_hot = jnp.sqrt(GAMMA*jnp.maximum(T[:-1], T[1:]))
    inflow = jnp.minimum(inflow, sound_hot)

    # Retain ordinary eddy transport in nonradiating gas. A larger
    # radiative bound permits faster exchange without imposing a flux.
    cap = area*p*jnp.maximum(speed, CP*inflow)
    jump = abs(jnp.diff(T))
    link = CP*base
    bounded = cap/jnp.where(jump > 0., jump, 1.)
    link = jnp.where(jump > 0., jnp.minimum(link, bounded), link)
    return link, cap, inflow, da
