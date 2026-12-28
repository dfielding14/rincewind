"""Collisions between comoving grains sharing one cloud layer."""

import jax.numpy as jnp

from .. import dust
from . import grain_budget, matter


def _change(mass, result, tolerance):
    """Limit processing per donor and enforce positivity during bin transfers."""
    # Include lost remnants. Double counting unresolved ejecta is conservative.
    processed = result.coagulated + result.ejected + result.unresolved
    fraction = (processed/jnp.where(mass > 0., mass, 1.)).max(-1)
    requested = fraction*jnp.maximum(1., result.change)
    return jnp.maximum(requested, tolerance*result.change)


def apply(p, opt, phases, extra, dt, flux=None):
    """Return unresolved products to neutral gas before depletion and ionization."""
    net, model = p.plasma, p.medium.grains
    law, weights = opt.medium.grain_collisions, opt.medium.layers
    ions, grains = matter.unpack(net, phases.material[:, 1:], model)
    x = matter.fractions(net, phases)
    ne, T = matter.thermal(net, phases, x)
    T = T[:, 1:]
    volume, radius = matter.cloud_volumes(phases, extra, weights)
    sigma = st = None
    if extra.cloud_K is not None:
        mass = phases.mass[:, 1:]
        sigma = jnp.sqrt((2./3.)*matter.flatten(extra.cloud_K)/jnp.where(mass > 0., mass, 1.))
        scale = matter.flatten(jnp.broadcast_to(radius[..., None], volume.shape))
        n = phases.density[:, 1:, None]*x[:, 1:]*net.weight
        H = n[..., :2].sum(-1)
        He = jnp.where(net.atomic_numbers[1] == 2, n[..., 2:5].sum(-1), 0.)
        molecules = 0. if opt.medium.molecular is None else n[..., -1]
        drag = None
        if law.plasma:
            drag = dust.plasma_drag.coefficients(model, net, grains, p.medium.grain_emission,
                                                  flux[:, 1:], T, n)
        st = dust.stokes(model, grains, sigma, scale, T, H, He, ne[:, 1:],
                         nH2=molecules, drag=law.drag, plasma=drag)
    before = grains.mass
    grains, result = dust.collide(model, grains, dt, matter.flatten(volume), T,
                                 sigma=sigma, stokes=st, law=law)
    ions += dust.coupling._neutral(net, result.unresolved @ model.nuclei)
    carriers = jnp.concatenate((ions, *grains), axis=-1)
    phases = phases._replace(material=phases.material.at[:, 1:].set(carriers))
    merged, ejected, lost = (grain_budget._materials(p, x.sum((0, 1))) for x in result[:3])
    extra = grain_budget.record(extra, phase=1, coagulated=merged, ejected=ejected,
                                unresolved=lost, eroded=lost)
    return phases, extra, _change(before, result, opt.change)
