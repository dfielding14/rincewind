"""Discrete cloud population balance with an evolving mean mass and velocity per bin."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .clouds import _checked
from .cold_flow import velocity
from .population import Sectional


class Events(NamedTuple):
    """Cell-integrated counts and kinetic energy losses."""

    fragment: jax.Array
    coagulate: jax.Array
    collision_loss: jax.Array
    projection_loss: jax.Array


def _no_pairs(model):
    return type(model.population) is Sectional and model.population.stick_probability == 0.


def hazards(s, model, cooling, *, dt=1.):
    """Split and per-partner merger frequencies, optionally scaled by dt."""
    if s.volume is None:
        raise ValueError("Sectional rates require cell volumes")
    split, kernel = model.population(s, model, cooling)
    floor = model.destroy_fraction*model.mass.masses[0]
    split = _checked(split, s.present & (s.mass > 2.*floor))
    if _no_pairs(model):
        return dt*split, kernel  # Identically zero for this built-in law.
    kernel = _checked(kernel, s.present[:, None] & s.present[None, :])
    reverse = kernel.swapaxes(0, 1)
    mean = .5*(kernel+reverse)
    # Multiply by the partner count last. N/V can underflow in cgs.
    pair = jnp.where(abs(kernel-reverse) <= 1.e-12*mean, dt*(mean/s.volume), jnp.nan)
    return dt*split, pair*s.N[None, :]


def _bin(mass, v, model):
    """Geometric mass boundaries and optional signed radial velocity edges."""
    pivot = jnp.asarray(model.mass.pivots)
    i = jnp.searchsorted(jnp.sqrt(pivot[:-1]*pivot[1:]), mass, side="right")
    edges = model.mass.velocity_edges
    if edges is None:
        return i
    return i*(len(edges)+1) + jnp.searchsorted(jnp.asarray(edges), v, side="right")


def rebin(C, model):
    """Place streams or cohorts on the model grid and measure projection loss."""
    bins = len(model.mass.masses)
    n = jnp.arange(C.shape[1])
    v = velocity(C)
    present = C[..., 4] > 0.
    dest = _bin(C[..., 0]/jnp.where(present, C[..., 4], 1.), v, model)
    dest = jnp.where(present, dest, (jnp.arange(len(C)) % bins)[:, None])
    result = jnp.zeros((bins, *C.shape[1:]), dtype=C.dtype).at[dest, n].add(C)
    dv = v-velocity(result)[dest, n]
    loss = .5*C[..., 0]*dv**2
    return result.at[dest, n, 2].add(-loss), loss.sum(0)


def _split_stage(C, fraction, daughter, v):
    """Each parent sends material to just one daughter bin."""
    n = jnp.arange(C.shape[1])
    keep = (1.-fraction[..., None])*C
    moved = fraction[..., None]*C
    count = moved[..., 4]
    after = keep.at[daughter, n].add(moved.at[..., 4].set(2.*count))
    mean = velocity(after)
    loss = .5*keep[..., 0]*(v-mean)**2
    loss = loss.at[daughter, n].add(.5*moved[..., 0]*(v-mean[daughter, n])**2)
    zero = jnp.zeros_like(count[0])
    events = Events(count.sum(0), zero, zero, loss.sum(0))
    return after.at[..., 2].add(-loss), events, fraction.max()


def _stage(C, s, dt, model, cooling, deposit=None):
    split, partner = hazards(s, model, cooling, dt=dt)
    # A cgs product may have finite mass even if its count underflows.
    # Leave both parents intact and allow for the RK half-weights.
    tiny = 8*jnp.finfo(C.dtype).tiny
    split = jnp.where(split*s.N < tiny, 0., split)
    # An unresolved transport tail may retain momentum after N underflows.
    v = velocity(C)
    daughter = _bin(.5*s.mass, v, model)
    if _no_pairs(model):
        return _split_stage(C, split, daughter, v)
    small = .5*partner*s.N[:, None] < tiny
    partner = jnp.where(small | small.swapaxes(0, 1), 0., partner)
    spent = split+partner.sum(1)
    pair_mass = s.mass[:, None]+s.mass[None, :]
    p = C[..., 1]/jnp.where(s.N > 0., s.N, 1.)
    product = _bin(pair_mass, (p[:, None]+p[None, :])/pair_mass, model)
    if model.mass.velocity_edges is not None:
        # At a bin edge rounding can depend on the order of the parents.
        # Both halves of a merger must enter one bin. Break ties upward.
        product = jnp.maximum(product, product.swapaxes(0, 1))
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
    energy = .5*reduced*(v[:, None]-v[None, :])**2
    collision = jnp.sum(meetings*energy, axis=(0, 1))
    after = after.at[..., 4].set(number).at[..., 2].add(-loss)
    if deposit is not None:
        after = deposit(C, after, product, meetings, energy)
    events = Events(pieces.sum(0), meetings.sum((0, 1)), collision,
                    jnp.maximum(0., loss.sum(0)-collision))
    return after, events, spent.max()


def advance(C, dt, model, cooling, states, *, sort=False, deposit=None):
    """Project and evolve all inventories with two-stage SSP Runge–Kutta.

    deposit(parents, after, product, meetings, energy) may return resolved
    merger energy to the products at each stage. Energy is per collision.
    The event ledger always reports the gross loss of bulk kinetic energy.
    """
    projection = jnp.zeros(C.shape[1], dtype=C.dtype)
    if sort:
        C, projection = rebin(C, model)
    if _no_pairs(model) and not model.population.fragment_efficiency:
        zero = jnp.zeros(C.shape[1], dtype=C.dtype)
        return C, Events(zero, zero, zero, projection), jnp.zeros((), dtype=C.dtype)
    trial, a, left = _stage(C, states(C, 0.), dt, model, cooling, deposit)
    end, b, right = _stage(trial, states(trial, dt), dt, model, cooling, deposit)
    events = jax.tree.map(lambda x, y: .5*(x+y), a, b)
    result = .5*(C+end)
    mean = velocity(result)
    loss = .25*(C[..., 0]*(velocity(C)-mean)**2+end[..., 0]*(velocity(end)-mean)**2)
    result = result.at[..., 2].add(-loss)
    events = events._replace(projection_loss=events.projection_loss+loss.sum(0)+projection)
    return result, events, jnp.maximum(left, right)
