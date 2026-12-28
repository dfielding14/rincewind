"""Photoionization in a dilute ensemble of pressure-confined clouds.

Every ion and grain sees the same photons. The diffuse field crosses
the wind, and the field inside a cloud includes photons born there.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .. import dust
from ..radiation.clouds import sphere_weights
from . import charge, composition, coupling, interface_cx, layers, matter, rays, scattered, trapping


class Sources(NamedTuple):
    lost: jax.Array       # erg/s per flattened phase
    intrinsic: jax.Array  # photons/s per phase and band
    area: jax.Array       # ion + dust absorption area before shielding
    eta: jax.Array        # exposure to external light
    own: jax.Array        # scalar photon flux born inside the same cloud
    opacity: jax.Array    # effective extinction per cm on the radial mesh
    wind: jax.Array       # photons/s entering the global field
    line_dust: jax.Array | None = None


def optics(p, model, a, extra):
    """Cloud geometry, grain absorption by band and scattering by transfer group."""
    area = jnp.zeros((*a.mass.shape, len(p.plasma.photon)))
    scatter = None
    if p.medium.grains is not None:
        _, state = matter.unpack(p.plasma, a.material, p.medium.grains)
        cross = dust.opacities(p.medium.grains, state)
        area = cross.absorption
        if model.scattering:
            scatter = cross.transport
            if p.medium.molecular is not None:
                scatter = scatter[..., p.medium.molecular.parent]
    volume, radius = matter.cloud_volumes(a, extra, model.layers)
    paths = None
    if model.clouds is not None and len(model.layers) > 1:
        volume0 = jnp.where(volume > 0., volume, jnp.asarray(model.layers))
        paths = jax.vmap(jax.vmap(lambda v: layers.geometry(v, xp=jnp)))(volume0)
    return area, volume, 2.*radius, paths, scatter


def exposure(weights, volume, diameter, paths, area, photons):
    """Return the layer averages of incident and internally generated light."""
    tau = matter.streams(area, weights)/jnp.where(volume > 0., volume, 1.)[..., None]
    tau *= diameter[..., None, None]
    emitted = matter.streams(photons, weights)
    if len(weights) == 1:
        eta, path = sphere_weights(tau, jnp)
        own = path*emitted
    else:
        eta, own, _ = jax.vmap(jax.vmap(layers.transfer))(paths, tau, emitted)
    total = volume.sum(-1)
    own = own/jnp.where(total > 0., total, 1.)[..., None, None]*diameter[..., None, None]
    return matter.flatten(eta), matter.flatten(own)


def embedded(fractions, volume, photons):
    """Move selected prompt photons inside the surviving layers of their own stream."""
    fraction = jnp.where(volume > 0., jnp.asarray(fractions), 0.)
    return matter.flatten(fraction[..., None]*photons[:, :, None, :])


def sources(p, opt, g, a, extra, fixed, y, ne, at):
    """True absorption and escaped emissivity of the shell ensemble."""
    grain, volume, diameter, paths, scatter = fixed
    net = p.plasma
    number = net.weight*y
    pairs = number*(a.mass.ravel()*ne)[:, None]
    gas = (a.mass.ravel()[:, None]*number) @ net.sigma
    area = gas.reshape(grain.shape)+grain
    lost = (pairs*charge.linear(net.power, at)).sum(axis=1)
    if extra.cx_rate is not None:
        power = extra.cx_rate[..., interface_cx.POWER].sum(1)
        lost = lost.at[::a.mass.shape[1]].add(power)
    number *= a.density.ravel()[:, None]
    line_dust = None
    if opt.medium.line_width is None:
        lost += (a.mass/a.density).ravel()*coupling.neutral_loss(net, at, number, ne)
    else:
        # Keep the tabulated loss here. Apply the line replacement just once.
        lost += (a.mass/a.density).ravel()*coupling.neutral_loss(net, at, number)
        args = p, opt.medium, a, extra, diameter, at, number, ne
        if len(opt.medium.layers) == 1:
            s, count = trapping.clouds(*args)
            lost += jnp.sum(count*(s.escaped.sum(-1)-s.reference), axis=1)
            line_dust = jnp.sum(count*s.destroyed.sum(-1), axis=1).reshape(a.mass.shape)
        else:
            s, _, reference = trapping.layered(*args)
            # Grain balance debits the receiving layer. Credit it here so
            # that each gas layer ultimately pays its own signed loss.
            deposit = s.destroyed.sum((1, 2))
            lost += s.cooling.sum((1, 2))-deposit-reference.sum(1)
            line_dust = deposit.reshape(a.mass.shape)
    emitted = jnp.zeros_like(grain)
    if opt.self_light:
        emitted = coupling.emission(net, at, pairs, number, (a.mass/a.density).ravel())
        emitted = emitted.reshape(grain.shape)
        if extra.cx_rate is not None:
            prompt = interface_cx.spectrum(p.medium.interface_cx, extra.cx_rate)
            emitted = emitted.at[:, 0].add(prompt)
    screen, interface = p.screen, extra.interface
    groups = p.medium.molecular
    if groups is not None:
        molecules = (y[:, -1]*net.weight[-1]).reshape(a.mass.shape)*a.mass
        area = area[..., groups.parent]+molecules[..., None]*groups.sigma
        emitted = groups.split(emitted)
        interface = groups.split(interface)
        if screen is not None:
            screen = screen[..., groups.parent]
    # The photon ledger already counts the full prompt spectrum in field().
    # Only the location of emission changes. The gas paid for the photons
    # through its mixing loss in the preceding mechanical step.
    intrinsic = emitted
    if opt.self_light and extra.interface_by_stream is not None:
        parents = extra.interface_by_stream
        if groups is not None:
            parents = groups.split(parents)
        inside = embedded(opt.medium.interface_sources, volume, parents)
        emitted = emitted.at[:, 1:].add(inside)
        interface = jnp.maximum(0., interface-inside.sum(1))
    extinction = area if scatter is None else area+scatter
    eta, own = jnp.ones_like(area), jnp.zeros_like(area)
    if opt.medium.clouds is not None:
        f, local = exposure(opt.medium.layers, volume, diameter, paths,
                            extinction[:, 1:], emitted[:, 1:])
        eta = eta.at[:, 1:].set(f)
        own = own.at[:, 1:].set(local)
    k = (eta*extinction).sum(1)/g.volume[:, None]
    opacity = k if screen is None else k+screen
    wind = (eta*emitted).sum(1) + (interface if opt.self_light else 0.)
    return Sources(lost, intrinsic, area, eta, own, opacity, wind, line_dust)


def field(p, opt, g, chords, a, extra, fixed, dt, stars, stored, y, ne, at, *, incident=None):
    """Transfer stellar and cooling photons for trial charge populations."""
    net, grains = p.plasma, fixed[0]
    k = len(net.photon)
    source = sources(p, opt, g, a, extra, fixed, y, ne, at)
    scatter = fixed[-1]
    groups = p.medium.molecular
    photon, sky, screen = net.photon, p.background, p.screen
    interface = extra.interface
    if groups is not None:
        stars, sky, interface = map(groups.split, (stars, sky, interface))
        grains = grains[..., groups.parent]
        photon = photon[groups.parent]
        if screen is not None:
            screen = screen[..., groups.parent]
    budget = pumping = None
    if scatter is None:
        light, outer = coupling.transport(g, chords, source.opacity, stars,
                                          source.wind, sky, stored, dt)
        field = source.eta*(light.path/g.volume[:, None])[:, None]+source.own
        radial = source.eta*(light.radial/g.volume[:, None])[:, None]
        radiant = field
    else:
        field, radiant, radial, light, outer, budget = scattered.solve(
            p, opt, g, chords, a, fixed, source, dt, stars, stored, incident)
    counts = source.area*field
    impulse = radial*(photon/rays.C)
    power = (source.area*radiant) @ photon
    force = (source.area*impulse).sum(-1)
    if budget is not None:
        force += (scatter*impulse).sum(-1)
        power += budget.work
    emitted = source.intrinsic.sum((0, 1))
    if opt.self_light:
        emitted += interface.sum(0)
    ledger = jnp.stack((stars+outer, emitted, counts.sum((0, 1)), light.escaped))
    shielded = 0. if screen is None else (screen*light.path).sum(0)
    boundary = light.boundary
    if groups is not None:
        if scatter is None:
            rates = field @ groups.moments
        else:
            # Photon counts set the yields. Absorbed power reflects work
            # done by earlier scatterings in the same subgroup.
            rates = jnp.concatenate((field @ groups.moments[:, :2],
                                     radiant @ groups.moments[:, 2:]), axis=-1)
        lw_force = (impulse @ groups.moments[:, 0]).ravel()
        pumping = jnp.column_stack((rates.reshape(-1, 4), lw_force))
        field, ledger = groups.join(field, k), groups.join(ledger, k)
        radiant = field if scatter is None else groups.join(radiant, k)
        if screen is not None:
            shielded = groups.join(shielded, k)
        if boundary is not None:
            boundary = groups.join(boundary, k)
    dust_power = fixed[0]*radiant*net.photon
    return coupling.Field(field.reshape(-1, k), source.lost,
                          power.ravel(), force.ravel(), ledger, light.stored,
                          shielded, boundary, dust_power,
                          (grains*impulse).sum(-1), budget, source.line_dust, h2=pumping)


def solve(p, opt, g, chords, a, extra, dt, stars, flux, stored):
    """Iterate charge states and self-light for diffuse and cold gas together."""
    net, weights = p.plasma, opt.medium.layers
    x = matter.fractions(net, a).reshape(-1, len(net.weight))
    rho, pressure = a.density.ravel(), a.pressure.ravel()
    volume = a.mass.ravel()/rho
    depleted = composition.variable(p)
    if opt.mode == "cie":
        return coupling.dark(g, net, rho, pressure, x, p.curve,
                             volume=volume, depleted=depleted)
    fixed = optics(p, opt.medium, a, extra)
    grains, vol, diameter, _, scatter = fixed
    dx = matter.flatten(jnp.broadcast_to(diameter[..., None], vol.shape))
    column = rho*jnp.column_stack((jnp.diff(g.edge), dx)).ravel()
    k = len(net.photon)
    incident = jnp.concatenate((flux[:, None], extra.flux), axis=1).reshape(-1, k)
    extinction = grains if scatter is None else grains+scatter
    steady = extinction.reshape(-1, k)/jnp.where(volume > 0., volume, 1.)[:, None]

    def sweep(y, ne, at, incident):
        return field(p, opt, g, chords, a, extra, fixed, dt, stars, stored, y, ne, at,
                     incident=incident)

    return coupling.illuminated(g, net, chords, opt, rho, pressure, x,
                                incident, dt, stars, p.background, stored,
                                steady, sweep=sweep, volume=volume,
                                column=column, depleted=depleted)
