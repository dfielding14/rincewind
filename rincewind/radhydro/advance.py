"""Split steps for one-dimensional radiation hydrodynamics in cgs."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import flux_memory
from ..physics import GAMMA
from . import (cohorts, coupling, electrons, entropy_mixing, gas, interior, material,
               multifluid, occupied, rays, reactions, stress, tube)


@dataclass(frozen=True)
class Options:
    mode: str = "nei"
    self_light: bool = True
    cfl: float = .4
    change: float = .1
    field_tol: float = 1.e-6
    comoving: bool = False
    light_travel: bool = False
    max_step: float = float("inf")
    temperature_floor: float = 0.
    geometry: object | None = None
    medium: object | None = None
    conduction: electrons.Spitzer | None = None
    material_substeps: int = 1


class State(NamedTuple):
    time: float
    cap: float
    U: jax.Array
    ions: jax.Array
    flux: jax.Array
    initial: jax.Array
    source: jax.Array
    boost: jax.Array
    out: jax.Array
    energy: jax.Array
    photons: jax.Array
    steps: int
    rejected: int
    sweeps: int
    shielded: jax.Array
    stored: tuple | None = None
    floor_heat: float = 0.
    contact_radius: float = 0.
    layer_edges: jax.Array | None = None
    boundary: jax.Array | None = None
    light_boundary: jax.Array | None = None
    medium: tuple | None = None
    element_out: jax.Array | None = None  # net export [inner, outer] by element, g
    conducted: jax.Array | None = None    # net outward electron heat across each moving face, erg
    initial_background: jax.Array | None = None  # initial photon inventory uses this sky


class Inputs(NamedTuple):
    grid: gas.Grid
    plasma: tuple
    chords: tuple | None
    history: tuple
    background: jax.Array
    injected: jax.Array | None
    curve: tuple | None
    screen: jax.Array | None
    mesh: material.Mesh | None = None
    reservoir: gas.Reservoir | gas._PressureReservoir | None = None
    medium: tuple | None = None
    enrichment: jax.Array | None = None  # ejecta/reference nuclei per gram by element
    background_table: jax.Array | None = None  # [age, group] on history[0]

    def sky(self, time):
        if self.background_table is None:
            return self.background
        return _interpolate(self.history[0], self.background_table, time)


def clouds_full(state):
    """Stop near unit filling before retries drive the timestep to roundoff."""
    return state.medium is not None and state.medium.peak_filling >= 1.-1.e-8


def _interpolate(t, table, time):
    """Linear interpolation in age with constant continuation at both ends."""
    if len(t) == 1:
        return table[0]
    i = jnp.clip(jnp.searchsorted(t, time)-1, 0, len(t)-2)
    w = jnp.clip((time-t[i])/(t[i+1]-t[i]), 0., 1.)
    return (1-w)*table[i] + w*table[i+1]


def forcing(history, time):
    """Mass, power and stellar photon rates at one age."""
    row = _interpolate(*history, time)
    return row[0], row[1], row[2:]


def _motion(p, opt, U, mass):
    if p.mesh is not None:
        return partial(material.stage, p.mesh, initial_mass=U[:, 0], injection=mass,
                       reservoir=p.reservoir, geometry=opt.geometry)


def _physical(rho, pressure, wind):
    return jnp.all((rho > 0.) & (pressure > 0.) & (wind >= -1.e-9) & (wind <= 1+1.e-9))


def _gas(p, opt, s, dt, mass, power):
    """Advance gas and ions everywhere, summing the actual fluxes and work."""
    carriers, tally = multifluid.transport(p, None)

    def evolve(g, U, ions, h, mass, power):
        g, good, U, ions, added, out, boost, *budget = gas.step(
            g, p.plasma, U, ions, h, mass, power, p.injected, opt.comoving,
            _motion(p, opt, U, mass), p.reservoir, carriers=carriers, tally=tally)
        elements = budget[0][0] if p.enrichment is not None else None
        return g, good, U, ions, (added, out, boost, elements)

    if opt.material_substeps == 1:
        return evolve(p.grid, s.U, s.ions, dt, mass, power)

    def more(current):
        elapsed, n, _, good, *_ = current
        return (elapsed < dt) & good & (n < 2*opt.material_substeps)

    def substep(current):
        elapsed, n, g, _, U, ions, totals = current
        time = s.time+elapsed
        limit = _wave_limit(p, opt, g, s._replace(U=U, time=time))
        left = dt-elapsed
        # Share a short remainder between the last two steps. A tiny
        # final displacement can round away on a compressed moving mesh.
        last = left <= limit*(1+1.e-12)
        h = jnp.where(last, left, jnp.minimum(limit, .5*left))
        mass, power, _ = forcing(p.history, time+.5*h)
        g, good, U, ions, delta = evolve(g, U, ions, h, mass, power)
        end = jnp.where(last, dt, elapsed+h)
        rho, _, pressure, wind = gas.primitive_gas(g, U).T
        good &= (end > elapsed) & _physical(rho, pressure, wind)
        good &= jnp.all(ions >= -1.e-14*U[:, :1])
        return end, n+1, g, good, U, ions, jax.tree.map(jnp.add, totals, delta)

    out = s.out if s.boundary is None else s.boundary
    totals = jax.tree.map(jnp.zeros_like, (s.source, out, s.boost, s.element_out))
    start = (0., 0, p.grid, True, s.U, s.ions, totals)
    elapsed, _, g, good, U, ions, totals = jax.lax.while_loop(more, substep, start)
    # If compression exhausts the substeps, trial discards every transfer.
    return g, good & (elapsed == dt), U, ions, totals


def trial(p, opt, s, dt):
    midpoint = s.time+.5*dt
    rates = forcing(p.history, midpoint)
    p = p._replace(background=p.sky(midpoint))
    hydro = _gas(p, opt, s, dt, *rates[:2]) if s.medium is None else None
    finish = partial(_finish, p, opt, s, dt, rates, hydro)
    if opt.material_substeps > 1:
        # Avoid a radiation sweep on a failed or incomplete moving grid.
        return jax.lax.cond(hydro[1], finish, lambda: s._replace(cap=.5*dt, rejected=s.rejected+1))
    return finish()


def _finish(p, opt, s, dt, rates, hydro):
    g, net = p.grid, p.plasma
    mass, power, stars = rates
    extra = s.medium
    enriched = p.enrichment is not None
    if extra is None:
        g, good, U, ions, budget = hydro
        added, out, boost, element_out = budget
    else:
        move = _motion(p, opt, s.U, mass)
        mix = interior.active(opt.medium)
        initial = s
        if mix and opt.medium.beam is None:
            extra, start_mix, prediction = interior.step(g, s.U, s.ions, extra, opt.medium, .5*dt)
            initial = s._replace(medium=extra)
        g, good, U, ions, added, out, boost, extra, lost, peak, heating, element_out = multifluid.hydro(
            p, opt, initial, dt, mass, power, move)
    if enriched:
        element_out += s.element_out
    boundary = s.boundary
    if boundary is not None:
        boundary = boundary + out
        out = out.sum(axis=0)
    radius = s.contact_radius if p.mesh is None else g.edge[len(p.mesh.hot)]
    layer = s.layer_edges
    if layer is not None:
        i = len(p.mesh.hot) + 1
        layer = g.edge[i:i+len(layer)]
    conducted = s.conducted
    thermal_change = 0.
    if opt.conduction is not None and opt.conduction.f > 0.:
        h = dt - jnp.maximum(0., opt.conduction.start-s.time)
        U, extra, heat, thermal_change, ok = jax.lax.cond(
            h > 0., lambda: electrons.step(g, net, opt, U, ions, extra, h),
            lambda: (U, extra, jnp.zeros_like(conducted), 0., True))
        conducted += heat
        good &= ok
    proxy = U if extra is None else occupied.full(g, U, extra.cold, opt.medium.displacement, extra.cloud_V)
    rho, _, pressure, wind = gas.primitive_gas(g, proxy).T
    good &= _physical(rho, pressure, wind)
    x = ions/U[:, :1]
    good &= jnp.all(x >= -1.e-14)
    x = jnp.maximum(0., x)
    chords, stored = p.chords, s.stored
    if opt.mode != "cie":
        if p.mesh is not None and opt.geometry is not None:
            chords = tube.paths(g, opt.geometry, len(chords.mu), chords.faces)
        elif p.mesh is not None:
            source = rays.split(g, p.mesh.source)
            chords = rays.geometry(source.edge, p.mesh.annuli), source
            if stored is not None:
                old = rays.split(p.grid, p.mesh.source)
                stored = rays.remap(stored, old.edge, source.edge, p.mesh.annuli)
    floor_heat = s.floor_heat
    if extra is None:
        if opt.mode == "cie":
            y, field, error, count = coupling.dark(g, net, rho, pressure, x, p.curve,
                                                   depleted=enriched)
        else:
            y, field, error, count = coupling.illuminated(
                g, net, chords, opt, rho, pressure, x, s.flux, dt, stars,
                p.background, stored, p.screen, depleted=enriched)
        U, ions, change, budget = coupling.update(
            g, net, U, ions, y, dt, field, opt.mode == "nei", enriched=enriched)
        if opt.temperature_floor > 0.:
            U, heat = coupling.minimum_temperature(
                g, net, U, ions, opt.temperature_floor, enriched=enriched)
            floor_heat += heat.sum()
    else:
        if opt.medium.beam is not None:
            from . import beam
            U, ions, extra, supplied, strength = beam.step(p, opt.medium, g, U, ions, extra, dt, s.flux)
            heating = heating+supplied
            peak = jnp.maximum(peak, strength)
            if mix:
                # Expose newly mixed material to the whole radiation step.
                # End-of-step mixing can swamp short-lived surface H I.
                extra, moved, _ = interior.step(g, U, ions, extra, opt.medium, dt)
                peak = jnp.maximum(peak, moved/opt.medium.clouds.step_fraction)
        U, ions, extra, field, change, budget, heat, error, count, ok = reactions.apply(
            p, opt, g, chords, U, ions, extra, dt, stars, s.flux, stored, heating=heating)
        if opt.medium.breakup is not None:
            extra, opening = multifluid.disperse(g, U, ions, extra, opt.medium, s.time+.5*dt, .5*dt)
            peak = jnp.maximum(peak, opening)
        if mix and opt.medium.beam is None:
            extra, end_mix, _ = interior.step(g, U, ions, extra, opt.medium, .5*dt, predict=prediction)
            peak = jnp.maximum(peak, (start_mix + end_mix)/opt.medium.clouds.step_fraction)
        budget = budget.at[0].add(lost)
        floor_heat += heat
        change = jnp.maximum(change, peak*opt.change)
        good &= ok
        if extra.axial is not None:
            good &= jnp.all((extra.axial >= 0.) & (extra.axial <= 1.))
        if extra.log_open is not None:
            good &= jnp.all(jnp.isfinite(extra.log_open) & (extra.log_open <= 1.e-12))
        if extra.J.shape[1]:
            good &= jnp.all(jnp.isfinite(extra.J))
    if conducted is not None:
        change = jnp.maximum(change, thermal_change)
    good &= s.time+dt > s.time
    good &= (error <= opt.field_tol) & (change <= opt.change)
    good &= jnp.all(jnp.isfinite(U)) & jnp.all(jnp.isfinite(ions))
    proxy = U if extra is None else occupied.full(g, U, extra.cold, opt.medium.displacement, extra.cloud_V)
    good &= jnp.all(gas.primitive_gas(g, proxy)[:, 2] > 0.)
    # Near thermal balance, taking the full ratio can alternate between
    # doubling the step and rejecting it. Dampen the response in log dt.
    ratio = .85*opt.change/jnp.maximum(change, 1.e-30)
    cap = dt*jnp.minimum(2., jnp.sqrt(ratio))
    light_boundary = s.light_boundary
    if light_boundary is not None:
        light_boundary += dt*field.light_boundary
    new = s._replace(time=s.time+dt, cap=cap, U=U, ions=ions, flux=field.flux,
                     light_boundary=light_boundary, medium=extra, element_out=element_out,
                     conducted=conducted,
                     contact_radius=radius, layer_edges=layer,
                     source=s.source+added, out=s.out+out, boost=s.boost+boost, boundary=boundary,
                     energy=s.energy+budget, photons=s.photons+dt*field.photons,
                     shielded=s.shielded+dt*field.shielded, stored=field.stored,
                     floor_heat=floor_heat, steps=s.steps+1, sweeps=s.sweeps+count)
    retry = s._replace(cap=.5*dt, rejected=s.rejected+1, sweeps=s.sweeps+count)
    return jax.lax.cond(good, lambda: new, lambda: retry)


def _wave_limit(p, opt, g, s, substeps=1):
    """Relax only the material cells' crossing times on the radiation step."""
    width = jnp.diff(g.edge)
    shortest = jnp.min(jnp.where(g.source > 0., width, jnp.inf))
    H = None
    proxy = s.U
    if s.medium is not None and opt.medium.displacement:
        if s.medium.cloud_V is None:
            H = occupied.enthalpy(g, s.medium.cold).sum(0)
            proxy = proxy.at[:, 2].add(H)
        else:
            proxy = occupied.full(g, s.U, s.medium.cold, True, s.medium.cloud_V)
            H = occupied.Offset(proxy[:, 2]-s.U[:, 2], 1.-s.medium.cloud_V.sum((0, 2))/g.volume)
    rho, velocity, pressure, _ = gas.primitive_gas(g, proxy).T
    relative = abs(velocity)
    w = jnp.zeros_like(g.edge)
    tensor = None
    if s.medium is not None and s.medium.axial is not None:
        tensor = stress.tensor(g, s.U, s.medium.KL, s.medium.axial)
    if p.mesh is not None:
        w = material.speeds(p.mesh, g, proxy, H, tensor)
        relative = jnp.maximum(abs(velocity-w[:-1]), abs(velocity-w[1:]))
    modulus = GAMMA*pressure
    if tensor is not None:
        # Check the frozen waves both before and after isotropization.
        relaxed = modulus+(3.-GAMMA)*(GAMMA-1.)*s.medium.KL[:, 2]/g.volume
        modulus = jnp.maximum(relaxed, tensor[2]*tensor[0])
    sound = jnp.sqrt(modulus/rho)
    if s.medium is not None and s.medium.J.shape[1]:
        if opt.medium.entropy_mixing:
            sound *= entropy_mixing.SIGNAL if tensor is None else entropy_mixing.AXIAL_SIGNAL
        else:
            sound *= flux_memory.SIGNAL
    wave = relative+sound
    crossing = width/wave
    if substeps > 1:
        i = len(p.mesh.hot)
        crossing = crossing.at[i:i+len(p.mesh.layer)].multiply(substeps)
    mass, power, _ = forcing(p.history, s.time)
    speed = jnp.sqrt(2*power/jnp.maximum(mass, 1.e-30))
    wind = jnp.where(mass > 0., shortest/speed, jnp.inf)
    dt = opt.cfl*jnp.minimum(jnp.min(crossing), wind)
    if s.medium is not None:
        dt = jnp.minimum(dt, multifluid.wave_limit(p, opt, g, s, w))
    return dt


@partial(jax.jit, static_argnames=("opt",))
def integrate(p, opt, start, stop, limit):
    """Advance to stop or return the last accepted state upon failure."""
    law = opt.medium.stripped if opt.medium else None
    clock = law.cohorts if law else None

    def shift(s):
        g = p.grid if p.mesh is None else material.grid(
            p.mesh, s.contact_radius, s.layer_edges, geometry=opt.geometry)
        return cohorts.shift(g, opt.medium, s, p.plasma)

    def step(current):
        s, retries = current
        g = p.grid if p.mesh is None else material.grid(
            p.mesh, s.contact_radius, s.layer_edges, geometry=opt.geometry)
        dt = jnp.minimum(_wave_limit(p, opt, g, s, opt.material_substeps), s.cap)
        # Midpoint forcing integrates each linear piece exactly. Resolve
        # even a short burst whose endpoints both have zero luminosity.
        ages = p.history[0]
        end = stop
        if len(ages) > 1:
            next_knot = jnp.searchsorted(ages, s.time, side="right")
            event = jnp.where(next_knot < len(ages), ages[next_knot], stop)
            end = jnp.minimum(stop, event)
        if clock is not None:
            end = clock._end(s.time, end)
        dt = jnp.minimum(dt, opt.max_step)
        # Avoid an extra roundoff-sized step before an event. Such a
        # step would also shrink the adaptive cap for the next interval.
        left = end-s.time
        dt = jnp.where(left <= dt*(1+1.e-12), left, dt)
        new = trial(p._replace(grid=g), opt, s, dt)
        arrived = (dt == left) & (new.steps > s.steps)
        failures = jnp.where(new.steps > s.steps, 0, retries+1)
        new = new._replace(time=jnp.where(arrived, end, new.time))
        if clock is not None:
            # Rejected steps have unchanged time. A checkpoint at the
            # boundary already contains the transfer into older cohorts.
            due = clock._index(new.time) > clock._index(s.time)
            new = jax.lax.cond(due, shift, lambda x: x, new)
        return new, failures

    def more(current):
        s, retries = current
        moving = (s.cap > 0.) & (s.time+s.cap > s.time)
        moving &= jnp.logical_not(clouds_full(s))
        count = s.steps+s.rejected-start.steps-start.rejected
        return (s.time < stop) & moving & (count < limit) & (retries < 64)

    return jax.lax.while_loop(more, step, (start, 0))[0]
