"""Split steps for one-dimensional radiation hydrodynamics in cgs."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import flux_memory
from ..physics import GAMMA
from . import (coupling, electrons, entropy_mixing, gas, interior, material,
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


def clouds_full(state):
    """Stop near unit filling before retries drive the timestep to roundoff."""
    return state.medium is not None and state.medium.peak_filling >= 1.-1.e-8


def forcing(history, time):
    """Linear interpolation in age with constant continuation at both ends."""
    t, table = history
    if len(t) == 1:
        row = table[0]
    else:
        i = jnp.clip(jnp.searchsorted(t, time)-1, 0, len(t)-2)
        w = jnp.clip((time-t[i])/(t[i+1]-t[i]), 0., 1.)
        row = (1-w)*table[i] + w*table[i+1]
    return row[0], row[1], row[2:]


def trial(p, opt, s, dt):
    g, net = p.grid, p.plasma
    mass, power, stars = forcing(p.history, s.time+.5*dt)
    move = None
    if p.mesh is not None:
        move = partial(material.stage, p.mesh, initial_mass=s.U[:, 0], injection=mass,
                       reservoir=p.reservoir, geometry=opt.geometry)
    extra = s.medium
    enriched = p.enrichment is not None
    if extra is None:
        carriers, tally = multifluid.transport(p, None)
        g, good, U, ions, added, out, boost, *budget = gas.step(
            g, net, s.U, s.ions, dt, mass, power, p.injected, opt.comoving, move, p.reservoir,
            carriers=carriers, tally=tally)
        element_out = budget[0][0] if enriched else None
    else:
        mix = opt.medium.internal is not None and opt.medium.internal.mixing > 0.
        initial = s
        if mix:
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
    good &= jnp.all((rho > 0.) & (pressure > 0.) & (wind >= -1.e-9) & (wind <= 1+1.e-9))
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
        U, ions, extra, field, change, budget, heat, error, count, ok = reactions.apply(
            p, opt, g, chords, U, ions, extra, dt, stars, s.flux, stored, heating=heating)
        if opt.medium.breakup is not None:
            extra, opening = multifluid.disperse(g, U, ions, extra, opt.medium, s.time+.5*dt, .5*dt)
            peak = jnp.maximum(peak, opening)
        if mix:
            extra, end_mix, _ = interior.step(g, U, ions, extra, opt.medium, .5*dt, predict=prediction)
            peak = jnp.maximum(peak, (start_mix + end_mix)/opt.medium.clouds.step_fraction)
        budget = budget.at[0].add(lost)
        floor_heat += heat
        change = jnp.maximum(change, peak*opt.change)
        good &= ok
        if extra.axial is not None:
            good &= jnp.all((extra.axial >= 0.) & (extra.axial <= 1.))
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


@partial(jax.jit, static_argnames=("opt",))
def integrate(p, opt, start, stop, limit):
    """Advance to stop or return the last accepted state upon failure."""
    def step(current):
        s, retries = current
        g = p.grid if p.mesh is None else material.grid(
            p.mesh, s.contact_radius, s.layer_edges, geometry=opt.geometry)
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
        crossing = jnp.min(width/wave)
        mass, power, _ = forcing(p.history, s.time)
        speed = jnp.sqrt(2*power/jnp.maximum(mass, 1.e-30))
        wind = jnp.where(mass > 0., shortest/speed, jnp.inf)
        dt = jnp.minimum(opt.cfl*jnp.minimum(crossing, wind), s.cap)
        if s.medium is not None:
            dt = jnp.minimum(dt, multifluid.wave_limit(p, opt, g, s, w))
        # Midpoint forcing integrates each linear piece exactly. Resolve
        # even a short burst whose endpoints both have zero luminosity.
        ages = p.history[0]
        end = stop
        if len(ages) > 1:
            next_knot = jnp.searchsorted(ages, s.time, side="right")
            event = jnp.where(next_knot < len(ages), ages[next_knot], stop)
            end = jnp.minimum(stop, event)
        dt = jnp.minimum(dt, opt.max_step)
        # Avoid an extra roundoff-sized step before an event. Such a
        # step would also shrink the adaptive cap for the next interval.
        left = end-s.time
        dt = jnp.where(left <= dt*(1+1.e-12), left, dt)
        new = trial(p._replace(grid=g), opt, s, dt)
        arrived = (dt == left) & (new.steps > s.steps)
        failures = jnp.where(new.steps > s.steps, 0, retries+1)
        return new._replace(time=jnp.where(arrived, end, new.time)), failures

    def more(current):
        s, retries = current
        moving = (s.cap > 0.) & (s.time+s.cap > s.time)
        moving &= jnp.logical_not(clouds_full(s))
        count = s.steps+s.rejected-start.steps-start.rejected
        return (s.time < stop) & moving & (count < limit) & (retries < 64)

    return jax.lax.while_loop(more, step, (start, 0))[0]
