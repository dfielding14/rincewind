"""Element and energy exchange between solids and their parent plasma."""

import jax.numpy as jnp

from .change import _evolve, _shrink
from .charging import capture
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


def erode(model, net, ions, state, decrement):
    """Lose a prescribed radius [cm] per size bin and release neutral atoms.

    Use a thermal or drift-integrated decrement. The ion inventory is
    extensive in gram equivalents. Erosion stores no ionization energy.
    """
    after, loss = _shrink(model, state, jnp.maximum(decrement, 0.))
    returned = jnp.maximum(loss @ model.nuclei, 0.)/jnp.where(net.nuclei > 0., net.nuclei, 1.)
    neutral = jnp.where(net.electrons == 0., returned[..., net.element], 0.)
    return ions+neutral, after


def react(model, net, ions, state, dt, nH, T, cold=0., *, flux=None):
    """Evolve one or more phases. Return gas ions, solids and released energy.

    Sputtered nuclei enter the neutral stages. Accreting nuclei are drawn
    pro rata by default and neutralize, releasing stored ionization
    energy [erg]. Add it to escaping infrared light in a transient network.
    Phase mass and momentum include solids and are unchanged.
    With dust.charged, supply the local scalar photon flux [cm⁻² s⁻¹ per
    group]. Graphite then draws selectively from C⁰ and C⁺.
    """
    return _react(model, net, ions, state, dt, nH, T, cold, flux, False)[:3]


def _react(model, net, ions, state, dt, nH, T, cold, flux, defer):
    gas = _gas(net, ions)
    c, carbon, rates = model.charging, None, None
    if c is not None:
        if flux is None:
            raise ValueError("Supply the local flux to dust.react, or zero for dark gas")
        loss, carbon, rates = capture(model, net, ions, state, dt, nH, T, cold, flux, defer)
    state, delta = _evolve(model, state, gas, dt, nH, T, cold, carbon)
    taken = jnp.maximum(-delta, 0.)
    if c is not None:
        taken = taken.at[..., net.element[c.stages[0]]].set(0.)
    captured = _deplete(net, ions, gas, taken)
    if c is not None:
        captured = captured + loss
    returned = jnp.maximum(delta, 0.)/jnp.where(net.nuclei > 0., net.nuclei, 1.)
    neutral = jnp.where(net.electrons == 0., returned[..., net.element], 0.)
    return ions-captured+neutral, state, captured @ net.binding, rates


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
