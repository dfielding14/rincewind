"""Element and energy exchange between solids and their parent plasma."""

import jax.numpy as jnp

from .change import evolve
from .model import grains
from .infrared import equilibrate
from .thermal import collisions, photoelectric


def _gas(net, ions):
    return (ions @ net.members)*net.nuclei


def solid(model, net, state):
    """Extensive solid inventory per element in the units of ions @ net.members.

    The sum of the gas and solid inventories is the total phase mass [g]
    for every element whose total abundance equals the network reference.
    """
    return (state.mass @ model.nuclei)/jnp.where(net.nuclei > 0., net.nuclei, 1.)


def _deplete(net, ions, available, taken):
    fraction = jnp.minimum(taken/jnp.where(available > 0., available, 1.), 1.)
    return ions*fraction[..., net.element]


def seed(model, net, ions, fraction=1.):
    """Partition undepleted ion inventories into gas ions and seed grains.

    Ions are extensive gram equivalents per charge stage. Fraction in [0,1]
    scales the model's initial depletion per phase. Removes nuclei in
    proportion to the charge fractions, leaving hydrogen and helium intact.
    """
    gas = _gas(net, ions)
    b = model.nuclei
    supply = gas[..., None, :]/jnp.where(b > 0., b, 1.)
    limit = jnp.min(jnp.where(b > 0., supply, jnp.inf), axis=-1)
    mass = limit*model.seed_weight*jnp.clip(fraction, 0., 1.)[..., None]
    captured = _deplete(net, ions, gas, mass @ b)
    return ions-captured, grains(model, mass)


def react(model, net, ions, state, dt, nH, T, cold=0.):
    """Evolve one or more phases. Return gas ions, solids and released energy.

    Sputtered nuclei enter the neutral stages. Accreting nuclei are drawn
    pro rata from the gas and neutralize, releasing stored ionization
    energy [erg]. Add it to escaping infrared light in a transient network.
    Phase mass and momentum include solids and are unchanged.
    """
    gas = _gas(net, ions)
    state, delta = evolve(model, state, gas, dt, nH, T, cold)
    captured = _deplete(net, ions, gas, jnp.maximum(-delta, 0.))
    returned = jnp.maximum(delta, 0.)/jnp.where(net.nuclei > 0., net.nuclei, 1.)
    neutral = jnp.where(net.electrons == 0., returned[..., net.element], 0.)
    return ions-captured+neutral, state, captured @ net.binding


def exchange(model, state, absorbed, flux, ne, nH, T, work=0., *, line_dust=None):
    """Return gas heat and escaping IR power [erg/s] for comoving dust.

    Supply true dust absorption in erg/s per group, scalar photon flux
    in cm⁻² s⁻¹ per group, physical gas densities in cm⁻³ and T in K.
    Work [erg/s] equals the dust absorption force times the midpoint
    speed of the phase. Optional line_dust [erg/s] transfers thermal
    gas energy to grains via locally absorbed, sub-band line photons.
    Heat + work + IR equals the total absorption in the supplied groups.
    """
    available = jnp.sum(absorbed, axis=-1)-work
    pe = jnp.minimum(photoelectric(model, state, absorbed, flux, ne, T), available)
    gain = pe if line_dust is None else pe-line_dust
    loss, ir = equilibrate(model, state, available-gain, collisions(model, state, ne, nH, T), T)
    return gain-loss, ir
