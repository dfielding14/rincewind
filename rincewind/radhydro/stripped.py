"""Give stripped gas a velocity and thermal and chemical history of its own."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cascade, cold_flow
from ..clouds import Exchange, Sizes, TEMPERATURE_RTOL
from ..physics import GAMMA
from . import matter, occupied


@dataclass(frozen=True)
class StrippedGas:
    """Alternative to prompt mass exchange. See docs/stripped-gas.md.

    dispersal is the rate of escape per crushing time. recovery bounds
    the return rate per sound crossing of a parent. support and stirring
    partition slip energy at birth between internal random motions of
    the stripped gas and diffuse turbulence. capture allocates a share
    of ram drag to condensation. breakup counts additional parents per
    launch mass stripped.
    """

    dispersal: float = .3
    recovery: float = 1.
    contrast: float = 3.
    support: float = 0.
    stirring: float = 0.
    capture: float = 0.
    breakup: float = 0.

    def __post_init__(self):
        if not all(isfinite(v) and v >= 0. for v in (self.dispersal, self.recovery)):
            raise ValueError("Dispersal and recovery rates must be finite and nonnegative")
        if not (isfinite(self.contrast) and self.contrast > 1.):
            raise ValueError("Choose a recovery contrast greater than one")
        if not (self.support >= 0. and self.stirring >= 0. and self.support+self.stirring <= 1.):
            raise ValueError("Slip energy fractions must be nonnegative and sum to at most one")
        if not 0. <= self.capture <= 1. or not 0. <= self.breakup < float("inf"):
            raise ValueError("Choose capture in [0, 1] and a finite nonnegative breakup rate")

    def check(self, model):
        clouds = model.clouds
        if clouds is None or not isinstance(clouds.mass, Sizes):
            raise ValueError("Use Sizes with a second, unforced stream for each parent")
        w = clouds.mass.weights
        if len(w) % 2 or any(w[len(w)//2:]):
            raise ValueError("The second half of the streams must have zero launch weights")
        if clouds.population != "fixed" or clouds.law != "fb22":
            raise ValueError("StrippedGas replaces the default mass exchange law on fixed classes")
        if model.exchange_depth != 1. or model.slip_heat:
            raise ValueError("StrippedGas transfers whole-cloud material and partitions slip at birth")
        if self.support and model.internal is None:
            raise ValueError("Internal support needs CloudTurbulence")
        if self.stirring and model.turbulence is None:
            raise ValueError("Diffuse stirring needs a Cascade")

    def front(self, s, model, cooling):
        """Split the ram impulse between capture and drag on either stream."""
        stick = self.capture*s.inv_cool/_safe(s.inv_mix+s.inv_cool)
        supply = abs(s.drag)/_safe(abs(s.slip))
        return Exchange(stick*supply, 0., (1.-stick)*s.drag)


class State(NamedTuple):
    hot: jax.Array
    material: jax.Array
    cold: jax.Array
    KL: jax.Array
    cloud_K: jax.Array | None


class Budget(NamedTuple):
    """Gross transfers by pair and shell before summing over the domain."""

    stripped: jax.Array
    returned: jax.Array
    entrained: jax.Array
    dispersed: jax.Array
    born: jax.Array
    removed: jax.Array
    splits: jax.Array
    slip_energy: jax.Array
    stirring: jax.Array
    dropout: jax.Array
    internal_drive: jax.Array
    internal_shed: jax.Array
    terminal: jax.Array
    extinct: jax.Array


def _safe(x):
    """Placeholder denominator for an absent stream."""
    return jnp.where(x > 0., x, 1.)


def _rates(g, model, state, hh):
    """Parent and hot feed, return to parent and escape into diffuse gas."""
    law, clouds = model.stripped, model.clouds
    U, C, KL = state.hot, state.cold, state.KL
    n = len(C)//2
    m, count = C[..., 0], C[..., 4]
    v = cold_flow.velocity(C)
    hc = matter.enthalpy(g, C)/_safe(m)
    # Specific enthalpies include turbulent pressure. At common
    # pressure the density contrast is the inverse enthalpy ratio.
    chi = hh/_safe(hc)
    rho = chi*(U[:, 0]/g.volume)
    radius = jnp.cbrt((3./(4.*jnp.pi))*(m/_safe(count))/_safe(rho))
    shear = abs(v-U[:, 1]/U[:, 0])/_safe(radius)
    mix = clouds.f_turb*shear
    if model.wake is not None:
        k = cascade.energy(KL)/U[:, 0]
        length = cascade.cloud_length(KL, _safe(radius))
        mix = model.wake.mixing(_safe(radius), mix, k, length)
    tolerance = TEMPERATURE_RTOL if model.displacement else 0.
    supply = jnp.where(chi[:n] > 1.+tolerance, 3.*m[:n]*mix[:n]/chi[:n], 0.)
    strip = clouds.f_mix*supply*jnp.sqrt(chi[:n])
    hot = clouds.f_cool*supply

    # A cooled stream can still be too fast to rejoin its parent gently.
    excess = hc[n:] + .5*(v[n:]-v[:n])**2
    ratio = excess/_safe(hc[:n])
    close = jnp.clip((law.contrast-ratio)/(law.contrast-1.), 0., 1.)
    close = jnp.where(m[:n] > 0., close, 0.)
    acoustic = jnp.sqrt((GAMMA-1.)*hc[:n])/_safe(radius[:n])
    recover = law.recovery*close*acoustic*jnp.minimum(m[:n], m[n:])
    escape = law.dispersal*(1.-close)*m[n:]*shear[n:]/jnp.sqrt(chi[n:])
    return strip, hot, recover, escape, radius[:n]


def _stage(g, model, state, dt, track):
    """One conservative forward Euler stage. All donor fluxes are extensive."""
    U, material, C, KL, K = state
    weights, law = model.layers, model.stripped
    core, tail = jnp.split(C, 2)
    M = U[:, 0]
    v = U[:, 1]/M
    mechanical = g.phi + .5*v*v
    diffuse, donor = occupied.intrinsic(g, U, C, model.displacement)
    hh = GAMMA*(donor[:, 2]/M - mechanical)
    strip, hot, back, escape, radius = _rates(diffuse, model, state, hh)
    # The solver retries when peak exceeds step_fraction. Keep the trial
    # states positive so even a rejected step can pass through chemistry.
    parents, parcels = jnp.split(jnp.asarray(model.clouds.mass.masses)[:, None], 2)
    splits = law.breakup*strip/parents
    rate = jnp.maximum(strip/_safe(core[..., 0]), (back+escape)/_safe(tail[..., 0]))
    rate = jnp.maximum(rate, splits/_safe(core[..., 4]))
    # Even a small escaping fraction can heat a low-mass diffuse phase.
    energy = .5*(strip/_safe(strip+hot))*hot*(v-cold_flow.velocity(core))**2
    shed = matter.enthalpy(g, tail)/_safe(tail[..., 0])
    heat = escape*(shed+.5*(v-cold_flow.velocity(tail))**2)
    thermal = M*hh/GAMMA-cascade.energy(KL)
    rates = (hot+escape).sum(0)/M
    rates = jnp.maximum(rates, GAMMA*hot.sum(0)/M+heat.sum(0)/thermal)
    rates = jnp.maximum(rates, law.stirring*energy.sum(0)/(M*hh/GAMMA))
    if model.displacement:
        # Residual slip heats the new stream and raises the common pressure.
        w = cold_flow.velocity(tail)
        mixed = .5*((strip+back)*(cold_flow.velocity(core)-w)**2 + hot*(v-w)**2)
        source = jnp.where(tail[..., 0] > 0., mixed, energy)
        rates = jnp.maximum(rates, source.sum(0)/thermal)
    peak = dt*jnp.maximum(rate.max(), rates.max())
    limit = dt/jnp.maximum(2.*peak, 1.)
    strip, hot, back, escape = (limit*x for x in (strip, hot, back, escape))
    take = strip/_safe(core[..., 0])
    home = back/_safe(tail[..., 0])
    lost = escape/_safe(tail[..., 0])
    thermal = GAMMA*hot/M
    fraction = hot/M

    # Withdrawing diffuse enthalpy includes the work done by its pressure.
    # Grains and ionic gram equivalents are carried in proportion to mass.
    donor = U.at[:, 2].set(M*(hh+mechanical))
    layers = matter.distribute(material, M*hh, weights)
    donor = jnp.column_stack((donor, jnp.zeros_like(M), layers))
    incoming = fraction[..., None]*donor
    outgoing = lost[..., None]*tail
    U = U + (outgoing[..., :4]-incoming[..., :4]).sum(0)
    passive = (outgoing[..., 5:]-incoming[..., 5:]).sum(0)
    material = material + matter.layers(passive, weights)[..., :-1].sum(-2)
    received = None
    if track is not None:
        received = jnp.stack([track(row[..., 5:]).sum((0, 1))
                              for row in (outgoing, incoming)])

    # Stripping shrinks the parents. Each new detached parcel has the
    # specified birth mass. Departures remove whole parcels.
    carry = take[..., None]*core - home[..., None]*tail
    parent = (core-carry).at[..., 4].set(core[..., 4]+limit*splits)
    born = (strip+hot)/parcels
    removed = (home+lost)*tail[..., 4]
    mixed = (tail+carry+incoming-outgoing).at[..., 4].set(tail[..., 4]+born-removed)

    # Inelastic birth loses exactly this much resolved kinetic energy.
    # Energy stays with the new gas unless diverted to a diffuse wake.
    energy *= limit
    stir = law.stirring*energy
    mixed = mixed.at[..., 2].add(-stir)
    U = U.at[:, 2].add(stir.sum(0))
    dropout = thermal*cascade.energy(KL)
    KL = KL*(1.-thermal.sum(0)[:, None])
    if law.stirring:
        source = jnp.stack((stir, stir*radius), axis=-1).sum(0)
        KL = KL.at[:, -2:].add(source)

    drive = shed = jnp.zeros_like(strip)
    if K is not None:
        drive = (law.support*energy + dropout)/GAMMA
        parent_K, mixed_K = jnp.split(K, 2)
        moved = take[..., None]*parent_K - home[..., None]*mixed_K
        shed = lost*mixed_K.sum(-1)
        added = drive[..., None]*jnp.asarray(weights)
        K = jnp.concatenate((parent_K-moved, mixed_K*(1.-lost[..., None])+moved+added))

    C = _heat(g, jnp.concatenate((parent, mixed)), weights)
    zero = jnp.zeros_like(strip)
    tally = Budget(strip, back, hot, escape, born, removed, limit*splits,
                   energy, stir, dropout, drive, shed, zero, zero)
    return State(U, material, C, KL, K), (tally, received), peak


def _finish(g, model, state, book):
    """Peel the last piece into its own stream when a parent disappears."""
    core, tail = jnp.split(state.cold, 2)
    parents, parcels = jnp.split(jnp.asarray(model.clouds.mass.masses)[:, None], 2)
    threshold = model.clouds.destroy_fraction*parents*core[..., 4]
    small = (core[..., 4] > 0.) & (core[..., 0] <= threshold)
    piece = jnp.where(small[..., None], core, 0.)
    born = piece[..., 0]/parcels
    if model.displacement:
        work = occupied.merge_work(g, state.hot, state.cold, piece, tail)
        state = state._replace(hot=state.hot.at[:, 2].add(work.sum(0)))
        tail = tail.at[..., 2].add(-work)
    tail = tail + piece.at[..., 4].set(born)
    C = _heat(g, jnp.concatenate((core-piece, tail)), model.layers)
    K = state.cloud_K
    if K is not None:
        a, b = jnp.split(K, 2)
        carried = jnp.where(small[..., None], a, 0.)
        K = jnp.concatenate((a-carried, b+carried))
    book = book._replace(stripped=book.stripped+piece[..., 0], born=book.born+born,
                         terminal=piece[..., 0], extinct=piece[..., 4])
    return state._replace(cold=C, cloud_K=K), book


def _heat(g, C, weights):
    """Share kinetic energy lost on joining a moving stream by layer mass."""
    row = matter.layers(C[..., 5:], weights)
    excess = matter.enthalpy(g, C)-row[..., -1].sum(-1)
    row = row.at[..., -1].add(excess[..., None]*jnp.asarray(weights))
    return C.at[..., 5:].set(row.reshape(C[..., 5:].shape))


def transfer(g, model, state, dt, track=None):
    """Two positive stages with a common clock and a conservative average."""
    first, a, peak = _stage(g, model, state, dt, track)
    last, b, change = _stage(g, model, first, dt, track)
    average = lambda x, y: .5*(x+y)
    new = jax.tree_util.tree_map(average, state, last)
    book, received = jax.tree_util.tree_map(average, a, b)
    new, book = _finish(g, model, new, book)
    return new, book, received, jnp.maximum(peak, change)
