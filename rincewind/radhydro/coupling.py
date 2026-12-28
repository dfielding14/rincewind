"""Exchange energy and radial momentum between a plasma and its radiation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import charge, exchange, fine, rays, tube
from .gas import primitive_gas
from ..physics import GAMMA
from ..radiation.atoms import K_B


class Field(NamedTuple):
    flux: jax.Array        # angle-integrated photons/cm²/s in each group
    lost: jax.Array        # bolometric power per shell
    absorbed: jax.Array    # energy per second absorbed per shell
    force: jax.Array       # radial force per shell
    photons: jax.Array     # external, wind, absorbed, escaping rates per group
    stored: tuple | None = None
    shielded: jax.Array | float = 0.
    light_boundary: jax.Array | None = None
    dust_power: jax.Array | None = None
    dust_force: jax.Array | None = None
    scattering: tuple | None = None
    line_dust: jax.Array | None = None    # thermal gas to grains via sub-band photons
    cx: tuple | None = None              # interface capture rates and encounter geometry
    h2: jax.Array | None = None          # molecular absorption moments, then all event rates


def transport(grid, chords, opacity, stars, wind, background, stored=None, dt=None):
    """Sweep all emitting and absorbing carriers. Return light and incident rates."""
    if isinstance(chords, tube.Paths):
        return tube.stellar_transport(chords, opacity, stars, wind, background, stored, dt)
    if isinstance(chords, rays.Chords):
        sources = grid.source[:, None]*stars + wind
        light = rays.transport(chords, opacity, sources, background, stored, dt)
    else:
        paths, source = chords
        light = rays.stellar_transport(paths, source, opacity, stars, wind, background, stored, dt)
    return light, jnp.pi*grid.area[-1]*background


def neutral_loss(net, at, number, ne=None):
    """Neutral collisions and density corrections to electron loss [erg/cm³/s]."""
    delta = fine.correction(net, at, number, ne)
    if net.neutral_lines is None:
        return delta
    partner, ion, table = net.neutral_lines
    pairs = number[:, partner]*number[:, ion]
    return delta+jnp.sum(pairs*charge.linear(table, at), axis=1)


def emission(net, at, pairs, number, volume=1.):
    """Electron and charge exchange photons/s, per cm³ for unit volume.

    pairs integrates electron times ion density over the volume. number
    holds ion densities [cm⁻³]. The chemistry step already deducts the
    whole prompt energy loss, including these photons.
    """
    light = charge.spectrum(net, at, pairs)
    for _, events, photons in exchange.channels(net.exchange, number, at):
        light += jnp.expand_dims(volume, -1)*(events @ photons)
    return light


def radiation(grid, net, chords, rho, x, ne, at, stars, background, self_light,
              stored=None, dt=None, screen=None):
    """Find the field of the current gas. Each absorbed photon gives E and E mu/c."""
    number = (x*net.weight)*rho[:, None]
    k = number @ net.sigma
    pairs = number*(grid.volume*ne)[:, None]
    loss = jnp.sum(pairs*charge.linear(net.power, at), axis=1)
    loss += grid.volume*neutral_loss(net, at, number, ne)
    wind = emission(net, at, pairs, number, grid.volume) if self_light else jnp.zeros_like(k)
    opacity = k if screen is None else k+screen
    light, outer = transport(grid, chords, opacity, stars, wind, background, stored, dt)
    shielded = 0. if screen is None else (screen*light.path).sum(axis=0)
    absorbed = k*light.path
    force = (k*light.radial) @ (net.photon/rays.C)
    budget = jnp.stack((stars+outer, wind.sum(0), absorbed.sum(0), light.escaped))
    return Field(light.path/grid.volume[:, None], loss, absorbed @ net.photon,
                 force, budget, light.stored, shielded, light.boundary)


def curve_loss(curve, T):
    """Bolometric CIE loss per n_H squared, zero below the first temperature."""
    logT = jnp.log10(T)
    # Allow roundoff in log10(10**x) at the table boundary.
    return jnp.where(logT >= curve[0][0]-1.e-12, jnp.interp(logT, *curve), 0.)


def dark(grid, net, rho, pressure, x, curve, *, volume=None, depleted=False):
    """Collisional equilibrium with an optional cooling curve per n_H squared."""
    zero = jnp.zeros_like(x)
    y, error = charge.at_pressure(net, rho, pressure, x, (zero, zero), depleted=depleted)
    ne, T = charge.thermal(net, rho, pressure, y, depleted=depleted)
    if curve is None:
        at = charge.interval(net.logT, T)
        loss = ne*rho*jnp.sum(y*net.weight*charge.linear(net.power, at), axis=1)
        loss += neutral_loss(net, at, (y*net.weight)*rho[:, None], ne)
    else:
        loss = (rho*net.nuclei[0])**2*curve_loss(curve, T)
    n, k = len(T), len(net.photon)
    volume = grid.volume if volume is None else volume
    field = Field(jnp.zeros((n, k)), volume*loss, jnp.zeros(n),
                  jnp.zeros(n), jnp.zeros((4, k)))
    return y, field, error, 0


def predict_flux(net, column, opacity, y, rates, incident, actual):
    """Estimate how self-shielding will change the next radiation iterate.

    For an incident beam crossing a uniform layer the mean flux scales
    as (1-exp(-tau))/tau. Its negative logarithmic slope is eta. Approximate
    the response of each abundant neutral by a two-state atom. Only the
    next guess changes. The full network and rays still set the residual.
    """
    tau = column[:, None]*opacity
    eta = jnp.where(tau < 1.e-4, tau*(.5-tau/12.),
                    1.-tau/jnp.expm1(jnp.clip(tau, 1.e-4, 700.)))
    flux = actual
    # Neutral H and the next neutral, usually He. H I and H II come first.
    for i in range(min(2, len(net.nuclei))):
        neutral = 2*i
        sigma = net.sigma[neutral]
        share = (y[:, neutral]*net.weight[neutral])[:, None]*sigma
        response = eta*incident*share/jnp.where(opacity > 0., opacity, 1.)
        # Solve the rank-one feedback across photon groups for this atom.
        # Bound the inverse near complete absorption, where the neutral
        # column can be almost exhausted in one chemistry step.
        denom = jnp.maximum(rates[:, i]-response @ sigma, .005*rates[:, i])
        gain = ((actual-incident) @ sigma)/denom
        flux = flux + gain[:, None]*response
    return jnp.clip(flux, .1*actual, 10.*actual)


def illuminated(grid, net, chords, options, rho, pressure, x, flux, dt, stars,
                background, stored=None, screen=None, *, sweep=None,
                volume=None, column=None, depleted=False):
    """Iterate opacity, emissivity and photo rates to a consistent photon field."""
    ne0, T0 = charge.thermal(net, rho, pressure, x, depleted=depleted)
    volume = grid.volume if volume is None else volume
    at0 = charge.interval(net.logT, T0)
    transient = options.mode == "nei"
    limit = 60 if transient else 1200
    predict = transient and stored is None
    frequency = 1/dt if transient else 1.e-40
    up = ne0[:, None] * charge.linear(net.impact, at0)
    if predict:
        column = rho*jnp.diff(grid.edge) if column is None else column
        neutral = slice(0, 3, 2)
        once = slice(1, 4, 2)
        alpha = charge.linear(net.alpha[:, once], at0)
        dark_rate = frequency+up[:, neutral]+ne0[:, None]*alpha

    def other(population, at):
        if net.exchange is None:
            return None
        number = (population*net.weight)*rho[:, None]
        return exchange.reactions(net.exchange, number, at)

    def advance(previous_ions, used, rates):
        # Freeze T and n_e. Each trial solves the same step from x.
        # Keep the exchange rates used in the solve for the residual below.
        y = charge.advance(net, x, ne0, at0, rates, dt, used, depleted=depleted)
        updated = other(y, at0)
        error = 0.
        if updated is not None:
            error = jnp.max(exchange.count_error(x, previous_ions, y, updated[0]+updated[1], dt))
        return y, used, updated, error

    def iterate(incident, extra, previous_ions, count, corrections=0, memory=None):
        rates = charge.photo(net, incident)
        if transient:
            ne, at = ne0, at0
            y, extra, updated, error = advance(previous_ions, extra, rates)
            if updated is not None:
                # If the counts disagree, update both partners once more
                # at fixed incident light before the costly ray sweep.
                refine = (error > options.field_tol) & (count+corrections < limit)
                y, extra, updated, error = jax.lax.cond(
                    refine, lambda: advance(y, updated, rates),
                    lambda: (y, extra, updated, error))
                corrections += refine
        else:
            y, error = charge.at_pressure(net, rho, pressure, x, rates, extra, depleted=depleted)
            ne, T = charge.thermal(net, rho, pressure, y, depleted=depleted)
            at = charge.interval(net.logT, T)
            updated = other(y, at)
        if sweep is None:
            field = radiation(grid, net, chords, rho, y, ne, at,
                              stars, background, options.self_light, stored, dt, screen)
        else:
            field = sweep(y, ne, at, incident)
        # Bound both the sensitivity of ion fractions and the photon dose.
        # For slow reactions dt limits the response even if rates vary rapidly.
        change = abs(field.flux-incident) @ net.sigma.T
        error = jnp.maximum(error, jnp.max(change/(frequency+up+rates[0]+rates[1])))
        opacity = (y*net.weight) @ net.sigma
        mismatch = (opacity*abs(field.flux-incident)) @ net.photon
        dose = (opacity*field.flux) @ net.photon
        scale = pressure/(rho*dt)
        error = jnp.maximum(error, jnp.max(mismatch/jnp.minimum(dose+1.e-3*scale, .002*scale)))
        if updated is not None:
            change = abs(extra[0]-updated[0])+abs(extra[1]-updated[1])
            scale = (frequency+up+rates[0]+rates[1]+extra[0]+extra[1]
                     + ne[:, None]*charge.linear(net.alpha, at))
            error = jnp.maximum(error, jnp.max(change/scale))
            field = field._replace(lost=field.lost+volume*updated[2])
            if not transient:
                # In cool gas the partners can alternately gain and lose
                # an electron. Accelerate only a slow equilibrium solve.
                balance = charge.imbalance(net, y, ne, at, rates)
                error = jnp.maximum(error, jnp.max(balance))
                gate = jnp.where(balance > options.field_tol, 0., options.field_tol)
                pair = updated[:2]
                residual = tuple(a-b for a, b in zip(pair, extra[:2]))
                if memory is not None:
                    mixed = jax.lax.cond(
                        count >= 8,
                        lambda: exchange.extrapolate(pair, residual, memory, scale, gate),
                        lambda: pair)
                    updated = (*mixed, updated[2])
                memory = pair, residual
        if predict:
            # Distributed sources can respond differently from a beam.
            # Back off if the measured field residual starts to grow.
            trust = jnp.ones_like(error)
            if memory is not None:
                _, previous, trust = memory
                trust = jnp.where((count >= 6) & (error > previous), .5*trust, trust)

            def guess():
                rate = dark_rate + rates[0][:, neutral] + rates[1][:, neutral]
                if extra is not None:
                    rate += extra[0][:, neutral]+extra[1][:, once]
                total = opacity if screen is None else opacity + screen/rho[:, None]
                trial = predict_flux(net, column, total, y, rate, incident, field.flux)
                return (1.-trust)*field.flux + trust*trial

            slow = (count >= 2) & (error > options.field_tol)
            memory = jax.lax.cond(slow, guess, lambda: field.flux), error, trust
        return y, field, error, updated, memory, corrections, count

    def repeat(previous):
        y, light, _, extra, memory, corrections, count = previous
        incident = memory[0] if predict else light.flux
        return iterate(incident, extra, y, count+1, corrections, memory)

    first = iterate(flux, other(x, at0), x, 1)

    def again(state):
        # Keep the limit on ion solves. Report only actual ray sweeps.
        corrections, count = state[-2:]
        return (state[2] > options.field_tol) & (count+corrections < limit)

    y, field, error, _, _, _, count = jax.lax.while_loop(again, repeat, first)
    if field.scattering is not None:
        error = jnp.maximum(error, field.scattering.error)
    return y, field, error, count


def update(grid, net, U, ions, y, dt, field, transient, *, enriched=False):
    """Apply the same absorption and emission to the gas and light ledgers."""
    mass = U[:, 0]
    new = mass[:, None]*y
    binding = (new-ions) @ net.binding
    impulse = field.force*dt
    radiant = (field.absorbed-field.lost)*dt
    # The equilibrium controls assign instantaneous fractions. The NEI
    # model instead pays for every change in ionization potential energy.
    energy = radiant-binding if transient else radiant
    after = U.at[:, 1].add(impulse).at[:, 2].add(energy)
    kinetic = impulse*(U[:, 1]+.5*impulse)/mass
    thermal = primitive_gas(grid, U)[:, 2]*grid.volume/(GAMMA-1)
    change = jnp.max(abs(energy-kinetic)/thermal)
    if transient:
        nuclei = ions @ net.weight if enriched else mass*net.nuclei.sum()
        charge_change = abs((new-ions) @ net.electrons) / nuclei
        change = jnp.maximum(change, jnp.max(charge_change))
    projected = 0. if transient else binding.sum()
    budget = jnp.array([dt*field.lost.sum(), dt*field.absorbed.sum(),
                        impulse.sum(), kinetic.sum(), projected])
    return after, new, change, budget


def minimum_temperature(grid, net, U, ions, floor, *, enriched=False):
    """Supply external heat [erg] at fixed mass, momentum and ion populations."""
    nuclei = ions @ net.weight if enriched else U[:, 0]*net.nuclei.sum()
    particles = nuclei + ions @ net.electrons
    pv = primitive_gas(grid, U)[:, 2]*grid.volume
    heat = jnp.maximum(K_B*floor*particles - pv, 0.)/(GAMMA-1)
    return U.at[:, 2].add(heat), heat
