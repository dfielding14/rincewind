"""Give stripped gas a velocity and thermal and chemical history of its own."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cascade, cold_flow
from ..clouds import Exchange, Sizes
from ..physics import GAMMA
from . import buoyancy, matter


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
    cloud_V: jax.Array | None = None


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
    # In a dilute transport tail the count can underflow before the mass.
    # Leave its inventories for cloud_sources to return to the diffuse gas.
    count = C[..., 4]
    m = jnp.where(count > 0., C[..., 0], 0.)
    v = cold_flow.velocity(C)
    hc = jnp.where(m > 0., matter.enthalpy(g, C)/_safe(m), 0.)
    if state.cloud_V is None:
        # At common pressure the density contrast is the inverse
        # enthalpy ratio, including the pressure of random motions.
        chi = hh/_safe(hc)
        rho = chi*(U[:, 0]/g.volume)
        internal = hc
    else:
        rho = m/_safe(state.cloud_V.sum(-1))
        chi = jnp.where(m > 0., rho*g.volume/U[:, 0], 1.)
        # Return compares the energies after equilibration at fixed P.
        # The current layer energies set the internal sound speed.
        layer = matter.layers(C[..., 5:], model.layers)[..., -1]
        internal = jnp.where(m > 0., layer.sum(-1)/_safe(m), 0.)
    radius = jnp.cbrt((3./(4.*jnp.pi))*(m/_safe(count))/_safe(rho))
    shear = abs(v-U[:, 1]/U[:, 0])/_safe(radius)
    mix = clouds.f_turb*shear
    if model.wake is not None:
        k = cascade.energy(KL)/U[:, 0]
        length = cascade.cloud_length(KL, _safe(radius))
        mix = model.wake.mixing(_safe(radius), mix, k, length)
    supply = jnp.where(chi[:n] > 1., 3.*m[:n]*mix[:n]/chi[:n], 0.)
    strip = clouds.f_mix*supply*jnp.sqrt(chi[:n])
    hot = clouds.f_cool*supply

    # A cooled stream can still be too fast to rejoin its parent gently.
    excess = hc[n:] + .5*(v[n:]-v[:n])**2
    ratio = excess/_safe(hc[:n])
    close = jnp.clip((law.contrast-ratio)/(law.contrast-1.), 0., 1.)
    close = jnp.where(m[:n] > 0., close, 0.)
    acoustic = jnp.sqrt((GAMMA-1.)*internal[:n])/_safe(radius[:n])
    recover = law.recovery*close*acoustic*jnp.minimum(m[:n], m[n:])
    escape = law.dispersal*(1.-close)*m[n:]*shear[n:]/jnp.sqrt(chi[n:])
    return strip, hot, recover, escape, radius[:n]


def _joined(a, b):
    """Bulk kinetic energy lost on joining two streams [erg]."""
    m, n = a[..., 0], b[..., 0]
    return .5*(m/_safe(m+n))*n*(cold_flow.velocity(a)-cold_flow.velocity(b))**2


def _stage(g, model, state, dt, track, pressure=None):
    """One conservative forward Euler stage. All donor fluxes are extensive."""
    U, material, C, KL, K, V = state
    weights, law = model.layers, model.stripped
    core, tail = jnp.split(C, 2)
    M = U[:, 0]
    v = U[:, 1]/M
    mechanical = g.phi + .5*v*v
    hh = GAMMA*(U[:, 2]/M - mechanical)
    strip, hot, back, escape, radius = _rates(g, model, state, hh)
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
    peeled, returned = take[..., None]*core, home[..., None]*tail
    carry = peeled-returned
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

    def carry_layers(x, gain):
        a, b = jnp.split(x, 2)
        moved = take[..., None]*a - home[..., None]*b
        added = gain[..., None]*jnp.asarray(weights)
        return jnp.concatenate((a-moved, b*(1.-lost[..., None])+moved+added))

    kinetic = None
    if V is not None:
        if pressure is None:
            pressure = buoyancy.pressure(g, state.hot)
        # Diffuse material enters at pressure balance. All subsequent
        # mixing heats the gas at the sum of the donor volumes.
        V = carry_layers(V, buoyancy.BETA*hot*hh/pressure)
        remnant = tail-returned-outgoing
        kinetic = jnp.concatenate((_joined(core-peeled, returned),
                                   _joined(remnant, peeled+incoming) + (energy-stir)))

    drive = shed = jnp.zeros_like(strip)
    if K is not None:
        # Diffuse dropout always includes its own pressure work.
        drive = ((law.support*energy + dropout)/GAMMA if V is None
                 else law.support*energy + dropout/GAMMA)
        shed = lost*jnp.split(K, 2)[1].sum(-1)
        K = carry_layers(K, drive)

    C = _heat(g, jnp.concatenate((parent, mixed)), weights, kinetic)
    zero = jnp.zeros_like(strip)
    tally = Budget(strip, back, hot, escape, born, removed, limit*splits,
                   energy, stir, dropout, drive, shed, zero, zero)
    return State(U, material, C, KL, K, V), (tally, received), peak


def _finish(g, model, state, book):
    """Peel the last piece into its own stream when a parent disappears."""
    core, tail = jnp.split(state.cold, 2)
    parents, parcels = jnp.split(jnp.asarray(model.clouds.mass.masses)[:, None], 2)
    threshold = model.clouds.destroy_fraction*parents*core[..., 4]
    small = (core[..., 4] > 0.) & (core[..., 0] <= threshold)
    piece = jnp.where(small[..., None], core, 0.)
    born = piece[..., 0]/parcels
    kinetic = None
    if state.cloud_V is not None:
        kinetic = jnp.concatenate((jnp.zeros_like(born), _joined(tail, piece)))
    tail = tail + piece.at[..., 4].set(born)
    C = _heat(g, jnp.concatenate((core-piece, tail)), model.layers, kinetic)

    def peel(x):
        if x is None:
            return None
        a, b = jnp.split(x, 2)
        carried = jnp.where(small[..., None], a, 0.)
        return jnp.concatenate((a-carried, b+carried))

    book = book._replace(stripped=book.stripped+piece[..., 0], born=book.born+born,
                         terminal=piece[..., 0], extinct=piece[..., 4])
    return state._replace(cold=C, cloud_K=peel(state.cloud_K), cloud_V=peel(state.cloud_V)), book


def _heat(g, C, weights, kinetic=None):
    """Share kinetic energy lost on joining a moving stream by layer mass."""
    row = matter.layers(C[..., 5:], weights)
    # At fixed volume the layer record is gamma times physical internal
    # energy. Use relative velocities to avoid subtracting bulk energy.
    excess = matter.enthalpy(g, C)-row[..., -1].sum(-1) if kinetic is None else GAMMA*kinetic
    row = row.at[..., -1].add(excess[..., None]*jnp.asarray(weights))
    return C.at[..., 5:].set(row.reshape(C[..., 5:].shape))


def transfer(g, model, state, dt, track=None):
    """Two positive stages with a common clock and a conservative average."""
    pressure = None if state.cloud_V is None else buoyancy.pressure(g, state.hot)
    first, a, peak = _stage(g, model, state, dt, track, pressure)
    last, b, change = _stage(g, model, first, dt, track, pressure)
    average = lambda x, y: .5*(x+y)
    new = jax.tree_util.tree_map(average, state, last)
    if new.cloud_V is not None:
        # Averaging momenta also mixes velocities at fixed total volume.
        kinetic = .5*_joined(state.cold, last.cold)
        new = new._replace(cold=_heat(g, new.cold, model.layers, kinetic))
    book, received = jax.tree_util.tree_map(average, a, b)
    new, book = _finish(g, model, new, book)
    return new, book, received, jnp.maximum(peak, change)
