"""Conserved carriers of gas ions, grain material and cloud enthalpy.

In transport each cloud stream carries [M, p, E, M_wind, N] followed
by one record [ions, dust mass, grain count, (grain area), H] per layer.
In radiation the diffuse gas and all cloud layers index one array of phases.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cascade, cold_flow, dust
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import gas, occupied
from .occupied import enthalpy


def seed(net, grains, x, amount):
    """Partition nuclei among gas and solids and pack the additive carriers."""
    if grains is None:
        return x
    ions, state = dust.seed(grains, net, x, amount)
    return jnp.concatenate((ions, *state), axis=-1)


def unpack(net, carriers, grains=None):
    """Return ionic gram equivalents and the model's conserved grain moments."""
    i = len(net.weight)
    kind = dust.GrainState if grains is None else grains.state_type
    parts = jnp.split(carriers[..., i:], len(kind._fields), axis=-1)
    return carriers[..., :i], kind(*parts)


def elements(net, grains, carriers):
    """Total gram equivalents of each element, summed over gas and solid."""
    ions, state = unpack(net, carriers, grains)
    total = ions @ net.members
    if grains is not None:
        total += dust.solid(grains, net, state)
    return total


def layers(record, weights):
    """View a flat passive inventory as a sequence of concentric layers."""
    return record.reshape(*record.shape[:-1], len(weights), record.shape[-1]//len(weights))


def feed(record, weights, depth, ni):
    """Ion fractions of the cloud material entering the interface."""
    y = layers(record, weights)[..., :ni]
    return y.sum(-2) if depth == 1. else y[..., -1, :]/weights[-1]


def distribute(carriers, heat, weights):
    """Distribute material and enthalpy among fixed layer mass fractions."""
    record = jnp.concatenate((carriers, heat[..., None]), axis=-1)
    expanded = record[..., None, :]*jnp.asarray(weights)[:, None]
    return expanded.reshape(*record.shape[:-1], len(weights)*record.shape[-1])


def partition(g, C, weights):
    """Preserve the ratios of layer enthalpies after work or mass transfer."""
    record = layers(C[..., 5:], weights)
    H = record[..., -1]
    total = H.sum(axis=-1, keepdims=True)
    share = jnp.where(total > 0., H/jnp.where(total > 0., total, 1.), jnp.asarray(weights))
    record = record.at[..., -1].set(share*enthalpy(g, C)[..., None])
    return C.at[..., 5:].set(record.reshape(C[..., 5:].shape))


def inventory(net, C, weights):
    """Cloud mass, momentum, energy, wind mass and stored ionization energy."""
    row = C.sum(axis=tuple(range(C.ndim-1)))
    binding = layers(row[5:], weights)[:, :len(net.weight)].sum(axis=0) @ net.binding
    return jnp.append(row[:4], binding)


def flatten(x):
    """[stream, shell, layer, ...] → [shell, stream × layer, ...]."""
    k, n, l = x.shape[:3]
    return x.swapaxes(0, 1).reshape(n, k*l, *x.shape[3:])


def streams(x, weights):
    """Inverse of flatten, including the case of no clouds."""
    n, p = x.shape[:2]
    return x.reshape(n, p//len(weights), len(weights), *x.shape[2:]).swapaxes(0, 1)


class Phases(NamedTuple):
    """[shell, phase, ...]. Phase zero is diffuse. Empty layers have zero mass."""

    mass: jax.Array
    velocity: jax.Array
    heat: jax.Array          # thermal energy in diffuse gas, thermal enthalpy in clouds
    pressure: jax.Array      # thermal part of each phase pressure
    density: jax.Array       # intrinsic to each phase
    material: jax.Array      # extensive, ions followed by the model's grain moments


def phases(g, U, ions, medium, weights, displacement=False):
    """Reconstruct thermodynamic states in pressure-confined cloud layers."""
    C = medium.cold
    record = layers(C[..., 5:], weights)
    g, U = occupied.intrinsic(g, U, C, displacement, medium.cloud_V)
    rho, v, P, _ = gas.primitive_gas(g, U).T
    energy = P*g.volume/(GAMMA-1.)-cascade.energy(medium.KL)
    thermal = (GAMMA-1.)*energy/g.volume
    m = C[..., 0, None]*jnp.asarray(weights)
    H = record[..., -1]
    confining = jnp.broadcast_to(P[:, None], m.shape)
    density = GAMMA/(GAMMA-1.)*confining*m/jnp.where(H > 0., H, 1.)
    if medium.cloud_V is not None:
        volume = jnp.where(m > 0., medium.cloud_V, 1.)
        density = m/volume
        confining = jnp.where(m > 0., ((GAMMA-1.)/GAMMA)*H/volume, confining)
    density = jnp.where(m > 0., density, rho[:, None])
    speed = jnp.broadcast_to(cold_flow.velocity(C)[..., None], m.shape)

    def stack(hot, cold):
        return jnp.concatenate((hot[:, None], flatten(cold)), axis=1)

    if medium.cloud_K is not None:
        fraction = GAMMA*medium.cloud_K/jnp.where(H>0., H, 1.)
        confining *= 1.-fraction
        H = H - GAMMA*medium.cloud_K
    material = jnp.concatenate((ions, medium.grains), axis=-1)
    return Phases(stack(U[:, 0], m), stack(v, speed), stack(energy, H),
                  stack(thermal, confining), stack(rho, density), stack(material, record[..., :-1]))


def fractions(net, a):
    """Ionic fractions relative to reference abundances, including depletion."""
    x = a.material[..., :len(net.weight)]/jnp.where(a.mass > 0., a.mass, 1.)[..., None]
    return jnp.where(a.mass[..., None] > 0., x, x[:, :1])


def thermal(net, a, x):
    """Electron density and temperature from the actual gas-phase particle count."""
    ne = a.density*(x @ net.electrons)
    T = a.pressure / (K_B*a.density*(x @ (net.weight+net.electrons)))
    return ne, T


def cloud_volumes(a, medium, weights):
    """Layer volumes and the radius of an individual cloud in each stream."""
    volumes = streams(a.mass[:, 1:]/a.density[:, 1:], weights)
    N = medium.cold[..., 4]
    radius = jnp.cbrt((.75/jnp.pi)*volumes.sum(-1)/jnp.where(N > 0., N, 1.))
    return volumes, radius
