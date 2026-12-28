"""Conservative radiation, chemistry and grain updates for all phases."""

from jax import lax
import jax.numpy as jnp

from .. import dust
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import buoyancy, charge, composition, grain_budget, grain_pairs, internal, irradiance, matter, medium
from . import interface_cx, multifluid, occupied, pairing, response


def _illumination(p, opt, g, chords, a, extra, dt, stars, flux, stored):
    """Prime the spectrum of a cold phase that has no previous light field."""
    prior = jnp.concatenate((flux[:, None], extra.flux), axis=1)
    if opt.mode == "cie" or opt.medium.clouds is None:
        return prior
    net = p.plasma
    y = matter.fractions(net, a)
    ne, T = matter.thermal(net, a, y)
    missing = (a.mass[:, 1:] > 0.) & ~jnp.any(extra.flux, axis=-1)
    if p.medium.grain_emission is None:
        missing &= T[:, 1:] <= 300.

    def prime():
        fixed = irradiance.optics(p, opt.medium, a, extra)
        field = irradiance.field(p, opt, g, chords, a, extra, fixed, dt, stars, stored,
                                 y.reshape(-1, len(net.weight)), ne.ravel(),
                                 charge.interval(net.logT, T.ravel()))
        return field.flux.reshape(prior.shape)

    return lax.cond(jnp.any(missing), prime, lambda: prior)


def _grains(p, a, dt, flux, implicit):
    """Deposit solids. Return binding energy and deferred gas reaction rates."""
    model, net = p.medium.grains, p.plasma
    if model is None:
        return a, 0., None
    ions, grains = matter.unpack(net, a.material, model)
    x = matter.fractions(net, a)
    _, T = matter.thermal(net, a, x)
    nH = composition.hydrogen(p, a.density, x)
    cold = 0. if T.shape[1] == 1 else (jnp.arange(T.shape[1]) > 0).astype(float)
    ions, grains, release, rates = dust.coupling._react(
        model, net, ions, grains, dt, nH, T, cold, flux, implicit)
    material = jnp.concatenate((ions, *grains), axis=-1)
    return a._replace(material=material), release.sum(), rates


def _midpoint(weights, mass, v, impulse):
    """Each cloud moves as a whole, even when only its skin absorbs photons."""
    cold = matter.streams(mass[:, 1:], weights)
    force = matter.streams(impulse[:, 1:], weights).sum(-1)
    total = cold.sum(-1)
    dv = force/jnp.where(total > 0., total, 1.)
    cold_dv = matter.flatten(jnp.broadcast_to(dv[..., None], cold.shape))
    return v+.5*jnp.column_stack((impulse[:, 0]/mass[:, 0], cold_dv))


def _infrared(p, a, y, field, v, flux, extra, dt, release, graphite=None):
    model, net = p.medium.grains, p.plasma
    if model is None:
        return extra, 0.
    power, work = jnp.zeros_like(flux), 0.
    if field.dust_force is not None:
        power, work = field.dust_power, field.dust_force*v
    if field.scattering is not None:
        s = field.scattering
        extra = medium.record(extra, scattering_work=dt*s.work,
                              escaped_light=dt*s.escaped, shielded_light=dt*s.shielded)
    _, solids = matter.unpack(net, a.material, model)
    ne, T = matter.thermal(net, a, y)
    local = field.line_dust
    if graphite is not None:
        # Loss of binding energy credits the gas. Transfer its grain share
        # through the same thermal balance as locally absorbed line photons.
        returned = a.mass*((y*(graphite.down+graphite.sink)) @ net.binding)
        deposit = (1.-model.charging.gas_heat)*returned
        local = deposit if local is None else local+deposit
    nH = composition.hydrogen(p, a.density, y)
    if p.medium.molecular is not None:
        # Count one grain impact at the H₂ thermal speed per molecule.
        nH += (2.**-.5-2.)*a.density*y[..., -1]*net.weight[-1]
    heat, ir = dust.exchange(model, solids, power, flux, ne, nH, T, work,
                             line_dust=local)
    extra = medium.record(extra, dust_absorbed=dt*power, dust_heat=dt*heat,
                          infrared=dt*ir.sum()+release)
    return extra, dt*ir


def _deposit(U, extra, weights, material, ni, flux, impulse, energy, heat):
    """Add the same recoil to the energy and momentum of each moving stream."""
    U = U.at[:, 1].add(impulse[:, 0]).at[:, 2].add(energy[:, 0])
    C = extra.cold
    kick = matter.streams(impulse[:, 1:], weights).sum(-1)
    work = matter.streams(energy[:, 1:], weights).sum(-1)
    C = C.at[..., 1].add(kick).at[..., 2].add(work)
    layers = jnp.concatenate((material[:, 1:], heat[:, 1:, None]), axis=-1)
    record = matter.streams(layers, weights)
    C = C.at[..., 5:].set(record.reshape(C[..., 5:].shape))
    extra = extra._replace(cold=C, grains=material[:, 0, ni:], flux=flux[:, 1:])
    return U, material[:, 0, :ni], extra


def _supply(U, extra, weights, cost):
    """Supply external heat if reversible pressure work crossed a floor."""
    U = U.at[:, 2].add(cost[:, 0])
    addition = matter.streams(cost[:, 1:], weights)
    C = extra.cold.at[..., 2].add(addition.sum(-1))
    layers = matter.layers(C[..., 5:], weights).at[..., -1].add(addition)
    C = C.at[..., 5:].set(layers.reshape(C[..., 5:].shape))
    return U, extra._replace(cold=C)


def apply(p, opt, g, chords, U, ions, extra, dt, stars, flux, stored, *, heating=0.):
    from . import compression, stiff

    net, weights = p.plasma, opt.medium.layers
    finite = opt.medium.displacement
    initial = extra if finite else None
    previous = buoyancy.pressure(g, occupied.full(g, U, extra.cold, finite, extra.cloud_V))
    a = matter.phases(g, U, ions, extra, weights, finite)
    incident = None
    if p.medium.grain_emission is not None:
        incident = _illumination(p, opt, g, chords, a, extra, dt, stars, flux, stored)
    if opt.medium.grain_collisions is not None:
        a, extra, grain_change = grain_pairs.apply(p, opt, a, extra, dt, incident)
    original = a.material
    if incident is None and p.medium.grains is not None and p.medium.grains.charging is not None:
        incident = _illumination(p, opt, g, chords, a, extra, dt, stars, flux, stored)
    a, release, graphite = _grains(p, a, dt, incident, opt.medium.implicit)
    m = a.mass
    endpoint = a
    rate, start = None, a.heat
    if extra.cloud_V is not None:
        prepare = compression.prepare if finite else response.prepare
        rate, start = prepare(opt.medium, a, extra, dt, previous)
    if opt.medium.implicit:
        # Include deferred launch and interface heat in the energy equation while
        # keeping the pre-heating density and temperature for the first guess.
        source = a._replace(heat=start+heating)
        y, field, error, count, endpoint = stiff.solve(
            p, opt, g, chords, source, extra, dt, stars, flux, stored,
            rate=rate, graphite=graphite)
    else:
        y, field, error, count = irradiance.solve(
            p, opt, g, chords, a, extra, dt, stars, flux, stored)
    y = y.reshape(*m.shape, len(net.weight))
    light = field.flux.reshape(*m.shape, len(net.photon))
    number = m[..., None]*y
    ni = len(net.weight)
    old = a.material[..., :ni]
    binding = (number-old) @ net.binding
    material = a.material.at[..., :ni].set(number)
    if graphite is not None:
        _, solids = matter.unpack(net, material, p.medium.grains)
        grains = dust.charging.deposit(p.medium.grains, net, number, solids, dt, graphite)
        material = jnp.concatenate((number, *grains), axis=-1)
    if p.medium.grains is not None:
        extra = grain_budget.react(p, extra, original, material)
    impulse = dt*field.force.reshape(m.shape)
    v = _midpoint(weights, m, a.velocity, impulse)
    kinetic = v*impulse
    extra, ir = _infrared(p, endpoint, y, field, v, light, extra, dt, release, graphite)
    emitted = dt*field.lost.reshape(m.shape)+ir
    absorbed = dt*field.absorbed.reshape(m.shape)
    transient = opt.mode == "nei"
    energy = heating+absorbed-emitted-(binding if transient else 0.)
    if field.cx is not None:
        extra, oxygen_change = interface_cx.record(p, extra, field.cx, dt, old, number)
        moved = interface_cx.electrons(weights, m, extra.cx_rate)
        energy += dt*moved*(net.binding[1]/net.weight[1])
    heat = a.heat+energy-kinetic

    # A temperature floor is an external source of heat. Report its cost.
    floors = jnp.full(m.shape[1], GAMMA*opt.medium.cloud_floor).at[0].set(opt.temperature_floor)
    minimum = K_B/(GAMMA-1.)*floors*(number @ (net.weight+net.electrons))
    cost = jnp.where(floors > 0., jnp.maximum(minimum-heat, 0.), 0.)
    has_floor = opt.medium.cloud_floor or opt.temperature_floor
    if rate is not None and finite:
        extra, cost, enthalpy, heat, motion, transfer = compression.deposit(
            rate, a, extra, opt.medium, start+energy-kinetic, minimum, has_floor)
        energy += transfer
    elif rate is not None:
        extra, cost, enthalpy, heat, motion, transfer = response.deposit(
            rate, a, extra, opt.medium, start+energy-kinetic, minimum, floors)
        energy += transfer
    elif opt.medium.internal is None:
        heat += cost
        enthalpy = heat
    else:
        extra, cost, enthalpy, heat = internal.radiate(extra, weights, a.heat, heat, minimum, floors)
    if finite and has_floor and rate is None:
        # Retain the fixed-pressure temperature change for timestep control,
        # but deposit only the heat required after pressure equilibration.
        K = None
        if opt.medium.internal is not None or opt.medium.turbulence is not None:
            K = internal.support(initial, m)
        needed = occupied.floor(a.heat, K, energy-kinetic, minimum)
        enthalpy += needed-cost
        cost = needed
    energy += cost
    # Sub-floor injection or an equilibrium ion assignment can require
    # a finite floor boost even in the limit dt -> 0.
    reference = jnp.maximum(a.heat, minimum)
    change = abs(heat-reference)/jnp.where(reference > 0., reference, 1.)
    if rate is not None:
        change = jnp.maximum(change, motion)
    if transient:
        nuclei = net.nuclei.sum() if p.enrichment is None else y @ net.weight
        if field.h2 is not None:
            extra = pairing.record(extra, field.h2, dt)
            if p.enrichment is not None:
                nuclei += y[..., -1]*net.weight[-1]
            paired = abs(number[..., -1]-old[..., -1])
            total = number[..., 0]+number[..., 1]+number[..., -1]
            change = jnp.maximum(change, paired/jnp.where(total > 0., total, 1.))
        electrons = abs((number-old) @ net.electrons)/nuclei
        change = jnp.maximum(change, electrons/jnp.where(m > 0., m, 1.))
    if opt.medium.grain_collisions is not None:
        change = change.at[:, 1:].max(grain_change)
    change *= stiff.weights(m, opt.medium)
    if field.cx is not None:
        change = change.at[:, 0].max(oxygen_change)
    assigned = 0. if transient else binding.sum()
    budget = jnp.stack((emitted.sum()+release, absorbed.sum(), impulse.sum(),
                        kinetic.sum(), assigned))
    U, ions, extra = _deposit(U, extra, weights, material, ni, light, impulse, energy, enthalpy)
    # A finite response already funded V_old dP and both floors in the
    # coupled heat equation. Pressure balance uses a separate correction.
    if rate is None:
        U, extra = multifluid.compress(g, U, extra, previous, opt.medium, initial=initial)
    final = matter.phases(g, U, ions, extra, weights, finite)
    if rate is None and not finite and opt.medium.clouds is not None and has_floor:
        missing = jnp.where(floors > 0., jnp.maximum(minimum-final.heat, 0.), 0.)
        if opt.medium.internal is not None:
            extra, missing, _, _ = internal.radiate(extra, weights, final.heat, final.heat, minimum, floors)
        U, extra = _supply(U, extra, weights, missing)
        cost += missing
        final = matter.phases(g, U, ions, extra, weights, finite)
    extra = medium.record(extra, cloud_floor=cost[:, 1:])
    # Cooling can collapse a newly formed stream within this step.
    # Check the dilute-volume assumption on both sides of the heat update.
    before = (a.mass[:, 1:]/a.density[:, 1:]).sum(1)
    after = (final.mass[:, 1:]/final.density[:, 1:]).sum(1)
    volume = jnp.maximum(before, after)
    peak = jnp.maximum(extra.peak_filling, jnp.max(volume/g.volume))
    extra = extra._replace(peak_filling=peak)
    valid = jnp.all((final.heat > 0.) | (m == 0.)) & jnp.all(m >= 0.)
    if extra.cloud_V is not None:
        alive = extra.cold[..., 0, None] > 0.
        valid &= jnp.all(jnp.where(alive, extra.cloud_V > 0., extra.cloud_V == 0.))
    if opt.medium.internal is not None:
        valid &= jnp.all(extra.cloud_K >= 0.) & jnp.all(jnp.isfinite(extra.cloud_K))
    valid &= jnp.all((heating == 0.) | (m > 0.))
    valid &= (peak < 1.) & jnp.all(extra.KL >= 0.) & jnp.all(jnp.isfinite(extra.cold))
    valid &= jnp.all(material >= 0.) & jnp.all(jnp.isfinite(material))
    field = field._replace(flux=light[:, 0])
    return U, ions, extra, field, change.max(), budget, cost.sum(), error, count, valid
