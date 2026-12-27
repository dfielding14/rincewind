"""Discrete cloud population balance with an evolving mean mass and velocity per bin."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .clouds import _checked
from .cold_flow import velocity


class Events(NamedTuple):
    """Cell-integrated counts and kinetic energy losses."""

    fragment: jax.Array
    coagulate: jax.Array
    collision_loss: jax.Array
    projection_loss: jax.Array


def hazards(s, model, cooling):
    """Split frequency and merger frequency with each partner bin, per cloud."""
    if s.volume is None:
        raise ValueError("Sectional rates require cell volumes")
    split, kernel = model.population(s, model, cooling)
    floor = model.destroy_fraction*model.mass.masses[0]
    split = _checked(split, s.present & (s.mass > 2.*floor))
    kernel = _checked(kernel, s.present[:, None] & s.present[None, :])
    reverse = kernel.swapaxes(0, 1)
    mean = .5*(kernel+reverse)
    kernel = jnp.where(abs(kernel-reverse) <= 1.e-12*mean, mean, jnp.nan)
    return split, (kernel/s.volume)*s.N[None, :]


def _bin(mass, v, model):
    """Geometric mass boundaries and optional signed radial velocity edges."""
    pivot = jnp.asarray(model.mass.pivots)
    i = jnp.searchsorted(jnp.sqrt(pivot[:-1]*pivot[1:]), mass, side="right")
    edges = model.mass.velocity_edges
    if edges is None:
        return i
    return i*(len(edges)+1) + jnp.searchsorted(jnp.asarray(edges), v, side="right")


def rebin(C, model):
    """Place each stream by mean mass and velocity. Return its projection loss."""
    n = jnp.arange(C.shape[1])
    v = velocity(C)
    present = C[..., 4] > 0.
    dest = _bin(C[..., 0]/jnp.where(present, C[..., 4], 1.), v, model)
    dest = jnp.where(present, dest, jnp.arange(len(C))[:, None])
    result = jnp.zeros_like(C).at[dest, n].add(C)
    dv = v-velocity(result)[dest, n]
    loss = .5*C[..., 0]*dv**2
    return result.at[dest, n, 2].add(-loss), loss.sum(0)


def _stage(C, s, dt, model, cooling):
    split, partner = hazards(s, model, cooling)
    split, partner = dt*split, dt*partner
    # A cgs product may have finite mass even if its count underflows.
    # Leave both parents intact and allow for the RK half-weights.
    tiny = 8*jnp.finfo(C.dtype).tiny
    split = jnp.where(split*s.N < tiny, 0., split)
    small = .5*partner*s.N[:, None] < tiny
    partner = jnp.where(small | small.swapaxes(0, 1), 0., partner)
    spent = split+partner.sum(1)
    # An unresolved transport tail may retain momentum after N underflows.
    v = velocity(C)
    daughter = _bin(.5*s.mass, v, model)
    pair_mass = s.mass[:, None]+s.mass[None, :]
    p = s.mass*v
    product = _bin(pair_mass, (p[:, None]+p[None, :])/pair_mass, model)
    i, n = jnp.arange(len(C))[:, None], jnp.arange(C.shape[1])

    # Fraction of the mass of each donor going to each destination. An
    # ordered pair contributes the donor's material and half a new cloud.
    weight = jnp.zeros_like(partner).at[i, i, n].set(1.-spent)
    weight = weight.at[daughter, i, n].add(split)
    weight = weight.at[product, i[:, None], n].add(partner)
    after = jnp.einsum("jin,inf->jnf", weight, C)
    pieces = s.N*split
    meetings = .5*partner*s.N[:, None]
    number = ((1.-spent)*s.N).at[daughter, n].add(2.*pieces)
    number = number.at[product, n].add(meetings)

    # Total variance lost on projection includes the inelastic collision.
    # Measure that part separately using the reduced mass of each pair.
    dv = v[None, :]-velocity(after)[:, None]
    loss = .5*jnp.sum(weight*s.M[None, :]*dv**2, axis=1)
    reduced = (s.mass[:, None]/pair_mass)*s.mass[None, :]
    collision = .5*jnp.sum(meetings*reduced*(v[:, None]-v[None, :])**2, axis=(0, 1))
    after = after.at[..., 4].set(number).at[..., 2].add(-loss)
    events = Events(pieces.sum(0), meetings.sum((0, 1)), collision,
                    jnp.maximum(0., loss.sum(0)-collision))
    return after, events, spent.max()


def advance(C, dt, model, cooling, states):
    """Two-stage SSP Runge–Kutta for the moments in each occupied bin."""
    trial, a, left = _stage(C, states(C, 0.), dt, model, cooling)
    end, b, right = _stage(trial, states(trial, dt), dt, model, cooling)
    events = jax.tree.map(lambda x, y: .5*(x+y), a, b)
    result = .5*(C+end)
    mean = velocity(result)
    loss = .25*(C[..., 0]*(velocity(C)-mean)**2+end[..., 0]*(velocity(end)-mean)**2)
    result = result.at[..., 2].add(-loss)
    events = events._replace(projection_loss=events.projection_loss+loss.sum(0))
    return result, events, jnp.maximum(left, right)
