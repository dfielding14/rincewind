"""Give stripped gas a velocity and thermal and chemical history of its own."""

from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import cascade, cold_flow
from ..clouds import Exchange, Sizes, TEMPERATURE_RTOL
from ..physics import GAMMA
from . import buoyancy, matter, occupied
from .birth_enthalpy import EnthalpySampling
from .cohorts import BirthIntervals
from .ratios import MixingRatios
from .surface_feed import SurfaceFeed


@dataclass(frozen=True)
class StrippedGas:
    """Alternative to prompt mass exchange. See docs/stripped-gas.md.

    dispersal is the rate of escape per crushing time. recovery bounds
    the return rate per sound crossing of a parent. support and stirring
    partition slip energy at birth between internal random motions of
    the stripped gas and diffuse turbulence. capture allocates a share
    of ram drag to condensation. breakup counts additional parents per
    launch mass stripped. ratios apportions newly mixed gas among
    streams that can cool and accelerate independently. Use surface
    to limit their formation by the available turbulent stress.
    residence gives mean times [s] for passing from one age bin
    to the next. The last bin can hold gas of any older age.
    sampling can align the birth enthalpies of a lognormal mixture.
    cohorts keeps successive birth intervals in separate streams.
    Use this or the mean residence times.
    """

    dispersal: float = .3
    recovery: float = 1.
    contrast: float = 3.
    support: float = 0.
    stirring: float = 0.
    capture: float = 0.
    breakup: float = 0.
    ratios: MixingRatios = MixingRatios()
    surface: SurfaceFeed | None = None
    residence: tuple = ()
    sampling: EnthalpySampling | None = None
    cohorts: BirthIntervals | None = None

    def __post_init__(self):
        times = tuple(float(v) for v in self.residence)
        if not all(isfinite(v) and v > 0. for v in times):
            raise ValueError("Mean residence times must be positive and finite (seconds)")
        object.__setattr__(self, "residence", times)
        if self.cohorts is not None and (times or not isinstance(self.cohorts, BirthIntervals)):
            raise ValueError("Use BirthIntervals or mean residence times")
        if not isinstance(self.ratios, MixingRatios):
            raise ValueError("Supply ratios as a MixingRatios instance")
        if self.sampling is not None:
            if not isinstance(self.sampling, EnthalpySampling):
                raise ValueError("Use EnthalpySampling with lognormal donor ratios")
            self.sampling._tilt(self.ratios)
        if not all(isfinite(v) and v >= 0. for v in (self.dispersal, self.recovery)):
            raise ValueError("Dispersal and recovery rates must be finite and nonnegative")
        if not (isfinite(self.contrast) and self.contrast > 1.):
            raise ValueError("Choose a recovery contrast greater than one")
        if not (self.support >= 0. and self.stirring >= 0. and self.support+self.stirring <= 1.):
            raise ValueError("Slip energy fractions must be nonnegative and sum to at most one")
        if not 0. <= self.capture <= 1. or not 0. <= self.breakup < float("inf"):
            raise ValueError("Choose capture in [0, 1] and a finite nonnegative breakup rate")

    @property
    def older(self):
        """Number of groups that receive no fresh material per mixture."""
        return self.cohorts.count if self.cohorts else len(self.residence)

    @property
    def groups(self):
        """Order streams first by age, then mixture, then parent."""
        return self.ratios._streams(self.older)

    def check(self, model):
        clouds = model.clouds
        if clouds is None or not isinstance(clouds.mass, Sizes):
            raise ValueError("Use Sizes with unforced streams for each parent")
        w = clouds.mass.weights
        n = self.groups.parents(len(w))
        if any(w[n:]):
            raise ValueError("Detached streams must have zero launch weights")
        if self.cohorts:
            if self.cohorts.entropy_after is not None and model.displacement:
                raise ValueError("Choosing cohorts by entropy requires a dilute cloud population")
            sizes = tuple(clouds.mass.masses[n:])
            if sizes != sizes[:n*len(self.ratios.hot)]*(self.older+1):
                raise ValueError("Repeat each mixture's birth mass in every cohort")
        if clouds.population != "fixed" or clouds.law != "fb22":
            raise ValueError("StrippedGas replaces the default mass exchange law on fixed classes")
        if model.exchange_depth != 1. or model.slip_heat:
            raise ValueError("StrippedGas transfers whole-cloud material and partitions slip at birth")
        if self.support and model.internal is None:
            raise ValueError("Internal support needs CloudTurbulence")
        if self.stirring and model.turbulence is None:
            raise ValueError("Diffuse stirring needs a Cascade")
        if self.surface is not None:
            if not isinstance(self.surface, SurfaceFeed):
                raise ValueError("Use SurfaceFeed for a stress-limited interface")
            if model.turbulence is None or model.internal is None:
                raise ValueError("SurfaceFeed needs turbulence in both phases")
            if min(clouds.f_cool, clouds.f_mix) <= 0. or clouds.c_drag > 2. or self.capture:
                raise ValueError("SurfaceFeed needs both donors, c_drag <= 2 and no prompt capture")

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
    """Gross transfers by detached stream and shell."""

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


def _portion(mass, total, inventory):
    """Keep a representable transfer even if mass/total underflows."""
    fraction = mass/total
    tiny = (mass > 0.) & (fraction < jnp.finfo(fraction.dtype).tiny)
    return jnp.where(tiny, mass, fraction)*jnp.where(tiny, inventory/total, inventory)


def _rates(g, model, state, hh, *, details=False, axial=None):
    """Parent and hot feed, return to parent and escape into diffuse gas."""
    law, clouds = model.stripped, model.clouds
    U, C, KL = state.hot, state.cold, state.KL
    groups = law.groups
    n = groups.parents(len(C))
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
    tolerance = TEMPERATURE_RTOL if model.displacement else 0.
    active = chi[:n] > 1.+tolerance
    offer = None
    if law.surface is None:
        supply = jnp.where(active, 3.*m[:n]*mix[:n]/chi[:n], 0.)
        peel = clouds.f_mix*supply*jnp.sqrt(chi[:n])
        feed = clouds.f_cool*supply
    else:
        wind, sound = law.surface.support(U[:, 0], hh, KL, axial)
        cold = (GAMMA-1.)*state.cloud_K[:n].sum(-1)/_safe(m[:n])
        slip = U[:, 1]/U[:, 0]-v[:n]
        offer = law.surface.offer(clouds, law.ratios, chi[:n], sound,
                                  slip, wind, cold, radius[:n]*mix[:n])
        area_rho = jnp.where(active, 3.*m[:n]/(chi[:n]*_safe(radius[:n])), 0.)
        peel = area_rho*offer.cloud
        feed = area_rho*offer.wind
    sampling, shift = groups, None
    if law.sampling is not None:
        # Thermal enthalpy gained per wind fraction of a nearly pure
        # piece of cloud. Wind eddies thermalize if the receiving
        # material cannot carry random motions.
        dh = hh - internal[:n]
        if state.cloud_K is not None:
            dh += GAMMA*state.cloud_K[:n].sum(-1)/_safe(m[:n])
            if model.turbulence is not None:
                dh -= GAMMA*cascade.energy(KL)/U[:, 0]
        tangent = offer.tangential if offer is not None else 1.
        heat = 1. - (law.support+law.stirring)*tangent
        if state.cloud_V is not None:
            # At fixed volume recoil raises internal energy. The
            # change in specific enthalpy is gamma times larger.
            heat *= GAMMA
        slip = U[:, 1]/U[:, 0]-v[:n]
        scale = (feed/_safe(peel))*(dh + .5*heat*slip**2)
        sampling, shift = law.sampling._weights(
            law.ratios, jnp.where(peel > 0., scale, 0.), law.older)
        if offer is not None:
            # The new velocities change the thrust needed at each angle.
            offer = law.surface.offer(clouds, sampling, chi[:n], sound,
                                      slip, wind, cold, radius[:n]*mix[:n])
            peel = area_rho*offer.cloud
            feed = area_rho*offer.wind
    strip = sampling.share(peel)
    hot = sampling.share(feed, hot=True)

    # A cooled stream can still be too fast to rejoin its parent gently.
    excess = hc[n:] + .5*(v[n:]-groups.repeat(v[:n]))**2
    ratio = excess/groups.repeat(_safe(hc[:n]))
    close = jnp.clip((law.contrast-ratio)/(law.contrast-1.), 0., 1.)
    close = jnp.where(groups.repeat(m[:n]) > 0., close, 0.)
    acoustic = jnp.sqrt((GAMMA-1.)*internal[:n])/_safe(radius[:n])
    # Bound the total return per crossing even if many mixtures cool.
    available = jnp.minimum(m[:n], groups.collect(m[n:]))
    if len(groups.cold) > 1:
        available = _portion(m[n:], groups.repeat(_safe(groups.collect(m[n:]))),
                             groups.repeat(available))
    recover = law.recovery*close*groups.repeat(acoustic)*available
    escape = law.dispersal*(1.-close)*m[n:]*shear[n:]/jnp.sqrt(chi[n:])
    rates = strip, hot, recover, escape, groups.repeat(radius[:n])
    return (rates, offer, shift) if details else rates


def _joined(a, b):
    """Bulk kinetic energy lost on joining two streams [erg]."""
    m, n = a[..., 0], b[..., 0]
    return .5*_portion(m, _safe(m+n), n)*(cold_flow.velocity(a)-cold_flow.velocity(b))**2


def _recovered(groups, left, returned):
    """Heat from joining all returning streams at their common new speed."""
    if len(groups.cold) == 1:
        return _joined(left, returned)
    mean = cold_flow.velocity(left + groups.collect(returned))
    dv = cold_flow.velocity(returned) - groups.repeat(mean)
    return .5*(left[..., 0]*(cold_flow.velocity(left)-mean)**2
               + groups.collect(returned[..., 0]*dv**2))


def _stage(g, model, state, dt, track, pressure=None, axial=None):
    """One conservative forward Euler stage. All donor fluxes are extensive."""
    U, material, C, KL, K, V = state
    weights, law = model.layers, model.stripped
    groups = law.groups
    n = groups.parents(len(C))
    core, tail = C[:n], C[n:]
    M = U[:, 0]
    v = U[:, 1]/M
    mechanical = g.phi + .5*v*v
    diffuse, donor = occupied.intrinsic(g, U, C, model.displacement)
    hh = GAMMA*(donor[:, 2]/M - mechanical)
    rates, offer, _ = _rates(diffuse, model, state, hh, details=True, axial=axial)
    strip, hot, back, escape, radius = rates
    # The solver retries when peak exceeds step_fraction. Keep the trial
    # states positive so even a rejected step can pass through chemistry.
    size = jnp.asarray(model.clouds.mass.masses)[:, None]
    initial = groups.repeat(size[:n])
    splits = law.breakup*strip/initial
    peeling = groups.collect(strip)/_safe(core[..., 0])
    breakup = groups.collect(splits)/_safe(core[..., 4])
    if law.breakup:
        # Count per second can underflow even if count per step is resolved.
        tiny = groups.collect((strip > 0.) & (splits < jnp.finfo(splits.dtype).tiny)) > 0
        per_object = groups.collect(strip)/_safe(core[..., 4])
        breakup = jnp.where(tiny, law.breakup*per_object/size[:n], breakup)
    rate = jnp.maximum(groups.repeat(jnp.maximum(peeling, breakup)),
                       (back+escape)/_safe(tail[..., 0]))
    # Even a small escaping fraction can heat a low-mass diffuse phase.
    slip = v-groups.repeat(cold_flow.velocity(core))
    energy = .5*(strip/_safe(strip+hot))*hot*slip**2
    shed = matter.enthalpy(g, tail)/_safe(tail[..., 0])
    heat = escape*(shed+.5*(v-cold_flow.velocity(tail))**2)
    thermal = M*hh/GAMMA-cascade.energy(KL)
    rates = (hot+escape).sum(0)/M
    rates = jnp.maximum(rates, GAMMA*hot.sum(0)/M+heat.sum(0)/thermal)
    rates = jnp.maximum(rates, law.stirring*energy.sum(0)/(M*hh/GAMMA))
    if model.displacement:
        # Residual slip heats the new stream and raises the common pressure.
        w = cold_flow.velocity(tail)
        parent = groups.repeat(cold_flow.velocity(core))
        mixed = .5*((strip+back)*(parent-w)**2 + hot*(v-w)**2)
        source = jnp.where(tail[..., 0] > 0., mixed, energy)
        rates = jnp.maximum(rates, source.sum(0)/thermal)
    peak = dt*jnp.maximum(rate.max(), rates.max())
    limit = dt/jnp.maximum(2.*peak, 1.)
    strip, hot, back, escape = (limit*x for x in (strip, hot, back, escape))
    take = strip/groups.repeat(_safe(core[..., 0]))
    home = back/_safe(tail[..., 0])
    lost = escape/_safe(tail[..., 0])

    # Withdrawing diffuse enthalpy includes the work done by its pressure.
    # Grains and ionic gram equivalents are carried in proportion to mass.
    donor = U.at[:, 2].set(M*(hh+mechanical))
    layers = matter.distribute(material, M*hh, weights)
    donor = jnp.column_stack((donor, jnp.zeros_like(M), layers))
    incoming = _portion(hot[..., None], M[:, None], donor)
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
    peeled, returned = take[..., None]*groups.repeat(core), home[..., None]*tail
    carry = peeled-returned
    count = core[..., 4]+limit*groups.collect(splits)
    splits = limit*splits
    if law.breakup:
        splits = jnp.where(groups.repeat(tiny), law.breakup*strip/initial, splits)
        count = jnp.where(tiny, core[..., 4]+groups.collect(splits), count)
    parent = (core-groups.collect(carry)).at[..., 4].set(count)
    born = (strip+hot)/size[n:]
    removed = (home+lost)*tail[..., 4]
    mixed = (tail+carry+incoming-outgoing).at[..., 4].set(tail[..., 4]+born-removed)

    # Inelastic birth loses exactly this much resolved kinetic energy.
    # Energy stays with the new gas unless diverted to a diffuse wake.
    energy *= limit
    shear = energy if offer is None else energy*groups.repeat(offer.tangential)
    stir = law.stirring*shear
    mixed = mixed.at[..., 2].add(-stir)
    U = U.at[:, 2].add(stir.sum(0))
    # Displacement accounts for pressure work in the shrinking donor volume.
    withdrawal = hot if model.displacement else GAMMA*hot
    dropout = _portion(withdrawal, M, cascade.energy(KL))
    KL = KL*(1.-(withdrawal/M).sum(0)[:, None])
    if law.stirring:
        source = jnp.stack((stir, stir*radius), axis=-1).sum(0)
        KL = KL.at[:, -2:].add(source)

    def carry_layers(x, gain):
        a, b = x[:n], x[n:]
        moved = take[..., None]*groups.repeat(a) - home[..., None]*b
        added = gain[..., None]*jnp.asarray(weights)
        return jnp.concatenate((a-groups.collect(moved), b*(1.-lost[..., None])+moved+added))

    kinetic = None
    if V is not None:
        if pressure is None:
            pressure = buoyancy.pressure(g, state.hot)
        # Diffuse material enters at pressure balance. All subsequent
        # mixing heats the gas at the sum of the donor volumes.
        V = carry_layers(V, buoyancy.BETA*hot*hh/pressure)
        remnant = tail-returned-outgoing
        returned_heat = _recovered(groups, core-groups.collect(peeled), returned)
        mixed_heat = _joined(remnant, peeled+incoming) + (energy-stir)
        kinetic = jnp.concatenate((returned_heat, mixed_heat))

    drive = shed = jnp.zeros_like(strip)
    if K is not None:
        # A volume-filling donor carries its actual K into the new stream.
        # In the dilute closure the dropout already includes pressure work.
        drive = ((law.support*shear + dropout)/GAMMA if V is None
                 else law.support*shear + dropout/GAMMA)
        if model.displacement:
            drive = law.support*shear/GAMMA+dropout
        shed = lost*K[n:].sum(-1)
        K = carry_layers(K, drive)

    C = _heat(g, jnp.concatenate((parent, mixed)), weights, kinetic)
    zero = jnp.zeros_like(strip)
    tally = Budget(strip, back, hot, escape, born, removed, splits,
                   energy, stir, dropout, drive, shed, zero, zero)
    return State(U, material, C, KL, K, V), (tally, received), peak


def _finish(g, model, state, book):
    """Distribute the last piece by stripped mass when a parent disappears."""
    groups = model.stripped.groups
    n = groups.parents(len(state.cold))
    core, tail = state.cold[:n], state.cold[n:]
    size = jnp.asarray(model.clouds.mass.masses)[:, None]
    threshold = model.clouds.destroy_fraction*size[:n]*core[..., 4]
    small = (core[..., 4] > 0.) & (core[..., 0] <= threshold)
    residual = jnp.where(small[..., None], core, 0.)
    piece = groups.share(residual)
    born = piece[..., 0]/size[n:]
    kinetic = None
    if state.cloud_V is not None:
        kinetic = jnp.concatenate((jnp.zeros_like(threshold), _joined(tail, piece)))
    elif model.displacement:
        work = occupied.merge_work(g, state.hot, state.cold, _joined(piece, tail))
        state = state._replace(hot=state.hot.at[:, 2].add(work.sum(0)))
        tail = tail.at[..., 2].add(-work)
    tail = tail + piece.at[..., 4].set(born)
    C = _heat(g, jnp.concatenate((core-residual, tail)), model.layers, kinetic)

    def peel(x):
        if x is None:
            return None
        carried = jnp.where(small[..., None], x[:n], 0.)
        return jnp.concatenate((x[:n]-carried, x[n:]+groups.share(carried)))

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


def _age(g, model, state, dt, reverse=False, initial=None):
    """Move material between age bins. Each pair has an exact positive update."""
    law = model.stripped
    if not law.residence:
        return state
    n = law.groups.parents(len(state.cold))
    width = n*len(law.ratios.cold)
    order = range(len(law.residence))
    if state.cloud_V is None and model.displacement and initial is None:
        initial = occupied.common_energy(g, state.hot, state.cold)
    for i in reversed(order) if reverse else order:
        birth = n+i*width
        young = slice(birth, birth+width)
        old = slice(birth+width, birth+2*width)
        loss = -jnp.expm1(-dt/law.residence[i])

        def move(x):
            if x is None:
                return None
            parcel = loss*x[young]
            return x.at[young].add(-parcel).at[old].add(parcel)

        C = move(state.cold)
        heat = None
        if state.cloud_V is not None:
            heat = _joined(loss*state.cold[young], state.cold[old])
        elif initial is not None:
            lost = _joined(loss*state.cold[young], state.cold[old])
            work = occupied.merge_work(g, state.hot, state.cold, lost, initial)
            C = C.at[old, :, 2].add(-work)
            state = state._replace(hot=state.hot.at[:, 2].add(work.sum(0)))
        C = C.at[old].set(_heat(g, C[old], model.layers, heat))
        state = state._replace(cold=C, cloud_K=move(state.cloud_K), cloud_V=move(state.cloud_V))
    return state


def transfer(g, model, state, dt, track=None, *, wake_source=False, axial=None):
    """Two positive stages with a common clock and a conservative average."""
    pressure = None if state.cloud_V is None else buoyancy.pressure(g, state.hot)
    law = model.stripped
    start = state.cold
    thermal = None
    if law.residence and model.displacement and state.cloud_V is None:
        thermal = occupied.common_energy(g, state.hot, start)
    state = _age(g, model, state, .5*dt, initial=thermal)
    first, a, peak = _stage(g, model, state, dt, track, pressure, axial)
    last, b, change = _stage(g, model, first, dt, track, pressure, axial)
    average = lambda x, y: .5*(x+y)
    new = jax.tree_util.tree_map(average, state, last)
    if new.cloud_V is not None:
        # Averaging momenta also mixes velocities at fixed total volume.
        kinetic = .5*_joined(state.cold, last.cold)
        new = new._replace(cold=_heat(g, new.cold, model.layers, kinetic))
    book, received = jax.tree_util.tree_map(average, a, b)
    new, book = _finish(g, model, new, book)
    if law.residence:
        before = new.cold
        new = _age(g, model, new, .5*dt, reverse=True, initial=thermal)
        # A small transfer at high relative speed can change the pressure
        # appreciably. Also limit residence clocks where gas was present.
        if thermal is not None:
            end = occupied.common_energy(g, new.hot, new.cold)
            peak = jnp.maximum(peak, jnp.max(jnp.abs(end/thermal-1.)))
        n = law.groups.parents(len(new.cold))
        width = n*len(law.ratios.cold)
        active = ((start[n:-width, :, 0] > 0.) | (before[n:-width, :, 0] > 0.)
                  | (new.cold[n:-width, :, 0] > 0.))
        active = active.reshape(len(law.residence), -1).any(1)
        clock = jnp.max(jnp.where(active, dt/jnp.asarray(law.residence), 0.))
        peak = jnp.maximum(peak, clock)
    result = new, book, received, jnp.maximum(peak, change)
    if wake_source:
        # Part of the first stage's stirring may leave gas in the second.
        loss = b[0].dropout.sum(0)/_safe(cascade.energy(first.KL))
        result += (book.stirring.sum(0)-.5*loss*a[0].stirring.sum(0),)
    return result


def stripped_rates(wind, state):
    """Instantaneous flows through detached streams before timestep limits.

    Rates have axes (detached stream, shell). The optional birth_shift
    has axes (parent, shell) and is dimensionless. Mass rates are in g/s.
    Slip energy dissipated inside the new mixtures, shear energy eligible
    for stirring and drift energy between the mixtures are rates in erg/s.
    These exclude any losses from joining older gas in the same stream.
    """
    cfg, x = wind.options.medium, state.medium
    if cfg is None or cfg.stripped is None:
        raise ValueError("Use a wind with StrippedGas")
    left = State(state.U, None, x.cold, x.KL, x.cloud_K, x.cloud_V)
    groups = cfg.stripped.groups
    n = groups.parents(len(x.cold))
    g = wind.grid(state)
    region, gas = occupied.intrinsic(g, state.U, x.cold, cfg.displacement)
    v = gas[:, 1]/gas[:, 0]
    hh = GAMMA*(gas[:, 2]/gas[:, 0]-g.phi-.5*v**2)
    rates, offer, shift = _rates(region, cfg, left, hh, details=True, axial=x.axial)
    peel, feed, back, lost, _ = rates
    total = peel+feed
    f = feed/_safe(total)
    mean = groups.collect(feed)/_safe(groups.collect(total))
    u = groups.repeat(v-cold_flow.velocity(x.cold[:n]))
    heat = .5*(peel/_safe(total))*feed*u**2
    drift = .5*total*((f-groups.repeat(mean))*u)**2
    values = dict(stripped=peel, entrained=feed, returned=back, dispersed=lost,
                  hot_fraction=f, slip_energy=heat, shear_energy=heat, drift_energy=drift)
    if shift is not None:
        values["birth_shift"] = shift
    if cfg.stripped.residence:
        width = n*len(cfg.stripped.ratios.hot)
        rates = [1./t for t in cfg.stripped.residence] + [0.]
        values["aging"] = x.cold[n:, :, 0]*jnp.repeat(jnp.asarray(rates), width)[:, None]
    if offer is not None:
        values.update(direct=feed*groups.repeat(offer.direct/_safe(offer.wind)),
                      shear_energy=heat*groups.repeat(offer.tangential))
    return jax.device_get(values)
