"""Radiative losses of an unresolved hot–cold interface in cgs."""

from dataclasses import replace
from functools import partial

import jax.numpy as jnp

from .. import bands, cascade, cloud_ratios, cloud_skin, cloud_sources, flux_memory
from ..physics import GAMMA
from ..radiation.atoms import K_B
from . import (buoyancy, capture, charge, composition, coupling, entropy_drive, entropy_mixing, events,
               gas, grain_budget, grain_passage, internal, matter, medium, occupied,
               reacting, response, stress, stripped)


def _mixed(net, weights, p_over_rho, cold, hot_passives, cold_passives, depth=1.):
    """Temperature and gas abundance at the geometric mean kinetic temperature."""
    ni = len(net.weight)
    x = matter.layers(hot_passives, weights)[..., :ni].sum(-2)
    y = matter.feed(cold_passives, weights, depth, ni)
    y = jnp.where(y.sum(-1, keepdims=True) > 0., y, x)
    particles = K_B*(net.weight+net.electrons)
    Th, Tc = p_over_rho/(x @ particles), cold/(y @ particles)
    # Isobaric mixing in the constant molecular weight limit.
    f = 1./(1.+jnp.sqrt(Th/Tc))
    mixed = y+f[..., None]*(x-y)
    return jnp.sqrt(Th*Tc), mixed, Tc, y


def _cooling(p, T, pressure, reference, *, spectrum=False):
    """CIE inverse cooling time or photon yield per erg of interface loss."""
    net = p.plasma
    at = charge.interval(net.logT, T.ravel())
    x = charge.linear(p.medium.collisional, at)
    if p.medium.molecular is not None:
        # Freeze H₂ on the mixing path. Only atomic gas assumes CIE.
        donor = reference.reshape(x.shape)
        abundance = donor[:, :-1] @ net.members[:-1]
        x = (x*abundance[:, net.element]).at[:, -1].set(donor[:, -1])
    elif composition.variable(p):
        abundance = reference.reshape(x.shape) @ net.members
        x *= abundance[:, net.element]
    P = jnp.broadcast_to(pressure, T.shape).ravel()
    rho = P/(K_B*T.ravel()*(x @ (net.weight+net.electrons)))
    number = rho[:, None]*(x*net.weight)
    ne = rho*(x @ net.electrons)
    pairs = number*ne[:, None]
    loss = (pairs*charge.linear(net.power, at)).sum(1)
    loss += coupling.neutral_loss(net, at, number, ne)
    if p.curve is not None:
        loss = (rho*net.nuclei[0])**2*coupling.curve_loss(p.curve, T.ravel())
    if spectrum:
        rates = charge.spectrum(net, at, pairs)
        yield_ = rates/jnp.where(loss > 0., loss, 1.)[:, None]
        return yield_.reshape((*T.shape, len(net.photon)))
    return ((GAMMA-1.)*loss/P).reshape(T.shape)


def cooling_times(p, opt, s):
    T, x, Tc, y = _mixed(p.plasma, opt.medium.layers, s.pressure/s.rho, s.temperature,
                          s.passive_hot, s.passive_cold, opt.medium.exchange_depth)
    P = getattr(s, "cold_pressure", None)
    if P is None:
        P = s.confining
    rates = dict(inv_cool=_cooling(p, T, s.pressure, x),
                 inv_cold=_cooling(p, Tc, P, y))
    if opt.medium.capture_nei:
        rates["inv_capture"] = reacting.rate(p, opt, s)
    elif p.medium.capture is not None:
        rates.update(capture.fields(p, opt, s))
    return rates


def _emit(p, opt, s, book):
    """Keep photons a surviving cloud can retain separate until the last substep."""
    entropy = isinstance(opt.medium.shear_drive, entropy_drive.EntropyDrive)
    if entropy and opt.medium.clouds.law.n_paths > 1 and s is not None and book.stirring is not None:
        heat = entropy_drive.light(opt.medium, s, book)
        photons, _ = capture.combine(p, opt, s, heat)
        return photons
    full, escaped = book.radiation-book.partial, book.partial
    if opt.medium.skin_heat or book.stirring is not None:
        donor = jnp.maximum(full-book.eddy_loss, 0.)
        stir = 0. if book.stirring is None else book.stirring
        reserve = stir + opt.medium.skin_heat*(donor-stir)
        if entropy and book.stirring is not None:
            reserve = stir+book.surface_heat
        elif opt.medium.shear_drive is not None:
            # This model drives motions from the heat already sent to the cloud.
            reserve = opt.medium.skin_heat*donor
        full = jnp.stack((full-reserve, reserve))
        escaped = jnp.stack((escaped, jnp.zeros_like(escaped)))
    if s is None:
        return jnp.zeros((*full.shape, len(p.plasma.photon)))
    if opt.medium.interface_light != "path":
        # Selective capture can reassign all donors between substeps.
        T, x, _, _ = _mixed(p.plasma, opt.medium.layers, s.pressure/s.rho,
                             s.temperature, s.passive_hot, s.passive_cold)
        return _cooling(p, T, s.pressure, x, spectrum=True)*book.radiation[..., None]
    photons, _ = capture.spectrum(p, opt, s, full, escaped)
    return photons


def _stream(p, model, g, U, ions, extra, dt, track):
    """Account for detached gas before applying drag and remnant loss."""
    material = jnp.concatenate((ions, extra.grains), axis=-1)
    state = stripped.State(U, material, extra.cold, extra.KL, extra.cloud_K, extra.cloud_V)
    initial = None
    if model.displacement and model.turbulence is not None:
        initial = occupied.intrinsic(g, U, extra.cold, True)
    new, b, received, peak, *source = stripped.transfer(
        g, model, state, dt, track, axial=extra.axial,
        wake_source=extra.axial is not None or model.cascade_delay)
    if model.cascade_delay:
        extra = extra._replace(stages=bands.deposit(extra.stages, new.KL, source[0], -1))
    old_axial = extra.axial
    if old_axial is not None:
        axial = stress.deposit(model.stress, old_axial, new.hot[:, 0], new.KL,
                               source[0], dt, before=extra.KL)
        extra = extra._replace(axial=axial)
    if model.entropy_mixing:
        keep = 1.-b.entrained.sum(0)/(U[:, 0]+.5*b.dispersed.sum(0))
        J = entropy_mixing.dilute(extra.J, extra.KL, new.KL, keep, axial=old_axial, next_axial=extra.axial)
        extra = extra._replace(J=J)
    elif model.turbulence is not None and model.turbulence.flux_memory:
        rho = U[:, 0]/initial[0].volume if extra.log_open is not None else None
        J = flux_memory.exchange(extra.J, U[:, 0], new.hot[:, 0],
                                 b.entrained.sum(0), b.dispersed.sum(0), density=rho, KL=extra.KL)
        extra = extra._replace(J=J)
    ni = len(p.plasma.weight)
    extra = extra._replace(cold=new.cold, KL=new.KL, cloud_K=new.cloud_K, cloud_V=new.cloud_V,
                           grains=new.material[:, ni:],
                           stripped=extra.stripped+jnp.stack(b).sum(-1))
    if received is not None:
        extra = grain_budget.record(extra, received=received)
    extra = medium.record(extra, growth=b.entrained, shedding=b.dispersed, splits=b.splits,
                          wake=b.stirring, dropout=b.dropout,
                          internal_drive=b.internal_drive, internal_shed=b.internal_shed)
    hot = new.hot
    if extra.cloud_V is not None:
        from .multifluid import compress
        hot, extra = compress(g, hot, extra, buoyancy.pressure(g, U), model)
    elif initial is not None:
        from .multifluid import exchange_work
        hot, extra = exchange_work(g, initial, hot, extra, model, b.entrained, b.dispersed)
    return hot, new.material[:, :ni], extra, peak


def _volumes(model, ambient, original, gap, V, C, cold, book):
    """Recover layer volumes from the signed work credit after mass exchange."""
    weights = model.layers
    layers = matter.layers(cold[..., 5:], weights)
    if model.exchange_depth == 1.:
        # Bulk transfer preserves each receiving layer's specific heat.
        # Other streams can have different temperature profiles.
        ratio = cold[..., 0]/jnp.where(C[..., 0]>0., C[..., 0], 1.)
        heat = matter.layers(C[..., 5:], weights)[..., -1]*ratio[..., None]
        layers = layers.at[..., -1].set(heat)
        cold = cold.at[..., 5:].set(layers.reshape(cold[..., 5:].shape))
    layer = layers[..., -1]
    if model.internal is not None:
        layer += GAMMA*book.cloud_K
    # Growth enters in pressure balance. Stripping and interior
    # boundaries carry the donor's actual specific volume.
    dV = (response.BETA*(layer-original)+(book.volume_credit-gap))/ambient
    alive = cold[..., 0, None] > 0.
    change = jnp.where(alive, abs(dV)/jnp.where(V>0., V, 1.), 0.)
    cold = cold.at[..., 2].add(book.volume_credit.sum(-1))
    return cold, jnp.where(alive, V+dV, 0.), change


def exchange(p, opt, g, U, ions, extra, time, dt, heating=0.):
    """Exchange at the cloud surface. Return deferred heat [erg] by phase."""
    net, model = p.plasma, opt.medium
    if model.molecular is not None:
        incoming = ions[:, -1]
    weights = model.layers
    skin = weights if model.exchange_depth < 1. else None
    track = None if p.medium.grains is None else partial(grain_budget.layers, p)
    selective = model.selective_capture
    if selective and selective.nodes:
        selective = partial(selective, window=partial(capture.window, p, opt))
    emit = None
    if model.interface_light == "path" or (selective and model.interface_light and p.curve is None):
        emit = partial(_emit, p, opt)
    stir = model.internal.incident if model.internal and model.internal.capture else None
    entropy = isinstance(model.shear_drive, entropy_drive.EntropyDrive)
    if entropy and model.clouds.f_cool:
        stir = partial(entropy_drive.retain, model)
    elif model.shear_drive is not None and model.skin_heat and model.clouds.f_cool:
        def stir(s, book):
            donor = jnp.maximum(book.radiation-book.eddy_loss-book.partial, 0.)
            # The equilibrium path and the resolved charge state can store
            # different energies. Use the actual recoil to pay for stirring.
            b = cloud_ratios.blends(s, model.clouds).speed_ratio
            shear = .5*book.grow*(b*(book.hstar-book.cstar))**2
            return jnp.minimum((model.skin_heat*s.layer_drive)*donor, shear)
    erode = partial(grain_passage.erode, p, opt) if model.capture_dust and model.clouds.f_cool else None
    react = partial(reacting.process, p, opt) if model.capture_nei else None
    clouds, fields = model.clouds, partial(cooling_times, p, opt)
    transfer = 0.
    if model.stripped is not None:
        U, ions, extra, transfer = _stream(p, model, g, U, ions, extra, dt, track)
        if model.stripped.capture:
            clouds = replace(clouds, law=model.stripped.front)
        else:
            clouds = replace(clouds, f_mix=0., f_cool=0.)
            fields = None
    material = jnp.concatenate((ions, extra.grains), axis=-1)
    passive = matter.distribute(material, jnp.zeros(len(ions)), weights)
    if clouds.sectional:
        before, extra, first, left, heating = events.coupled(
            g, jnp.column_stack((U, passive)), extra, model, p.medium.collisions, fields,
            time, .5*dt, heating, sort=clouds.mass.velocity_edges is not None)
        U = before[:, :4]
    C = extra.cold
    work = None
    if model.displacement:
        work = (occupied.BETA*matter.enthalpy(g, C).sum(0) if extra.cloud_V is None
                else occupied.credit(g, C, extra.cloud_V).sum(0))
    grid = g
    cell = g.volume if model.displacement else None
    g, U = occupied.intrinsic(g, U, C, model.displacement, extra.cloud_V)
    gap, density = None, None
    if extra.cloud_V is not None:
        ambient = buoyancy.pressure(g, U)[:, None]
        original = matter.layers(C[..., 5:], weights)[..., -1]
        gap = ambient*extra.cloud_V-response.BETA*original
        C = C.at[..., 2].add(-gap.sum(-1))
        density = response.density(C[..., 0], extra.cloud_V, skin)
    if model.internal is not None:
        a = matter.phases(g, U, ions, extra, weights)
        volumes, radius = matter.cloud_volumes(a, extra, weights)
        vol = volumes.sum(-1)
        chi = C[..., 0]/jnp.where(vol>0., vol, 1.)/a.density[:, 0]
        C = internal.shift(C, -GAMMA*extra.cloud_K, weights)
    Tc = cloud_sources.cloud_temperature(C, g.phi, model.clouds)
    hot = jnp.concatenate((U, passive), axis=-1)
    KL = None if model.turbulence is None else extra.KL
    surface = extra.surface if model.clouds.stretching else None
    after, cold, book, peak = cloud_sources.exchange_cells(
        hot, C, g.volume, g.phi, dt, clouds, cooling=p.medium.collisions,
        position=g.center, time=time,
        temperature=Tc, fields=fields, cloud_K=extra.cloud_K,
        cloud_density=density, volume_credit=gap, cell_volume=cell,
        KL=KL, wake=model.wake, confinement=True, surface=surface, skin=skin, track=track,
        retained_mass=extra.retained_mass, emit=emit, stir=stir, binary=False,
        erode=erode, selective=selective, react=react)
    if track is not None:
        extra = grain_budget.record(extra, received=book.received)
    if book.passage is not None:
        processed, lost = book.passage
        extra = grain_budget.record(extra, capture_processed=processed, capture_eroded=lost)
        extra = grain_budget.record(extra, phase=1, eroded=lost.sum(0))
    if extra.axial is not None or model.cascade_delay or model.entropy_mixing:
        removed = book.grow.sum(0)/(U[:, 0]+.5*book.loss.sum(0))
        source = book.wake_energy.sum(0)*(1.-.5*removed)
    if model.cascade_delay:
        extra = extra._replace(stages=bands.deposit(extra.stages, book.KL, source, -1))
    old_axial = extra.axial
    if old_axial is not None:
        axial = stress.deposit(model.stress, old_axial, after[:, 0], book.KL, source, dt, before=KL)
        extra = extra._replace(axial=axial)
    if model.entropy_mixing:
        J = entropy_mixing.dilute(extra.J, KL, book.KL, 1.-removed, axial=old_axial, next_axial=extra.axial)
        extra = extra._replace(J=J)
    elif KL is not None and model.turbulence.flux_memory:
        rho = U[:, 0]/g.volume if extra.log_open is not None else None
        J = flux_memory.exchange(extra.J, U[:, 0], after[:, 0],
                                 book.grow.sum(0), book.loss.sum(0), density=rho, KL=KL)
        extra = extra._replace(J=J)
    material = matter.layers(after[:, 4:], weights)[..., :-1].sum(-2)
    if stir is not None:
        gain = jnp.where(cold[..., 0] > 0., book.stirring, 0.)
        book = book._replace(stirring=gain)
        if model.shear_drive is None or entropy:
            book = book._replace(radiation=book.radiation-gain)
    retained = 0.
    if model.skin_heat:
        # Only a surviving stream can accept heat. Turbulent dropout and
        # partial cooling of escaping parcels remain prompt losses.
        donor = jnp.maximum(book.radiation-book.eddy_loss-book.partial, 0.)
        heat = book.surface_heat if entropy and stir is not None else model.skin_heat*donor
        retained = jnp.where(cold[..., 0] > 0., heat, 0.)
        book = book._replace(radiation=book.radiation-retained)
        if model.shear_drive is not None and stir is not None and not entropy:
            retained -= book.stirring
        # Phase 0 is diffuse. The last layer of each stream is its surface.
        n = len(weights)
        heat = jnp.zeros((len(U), 1+len(C)*n)).at[:, n::n].set(retained.T)
        heating = heating+heat
    light = jnp.zeros_like(extra.interface)
    parents = extra.interface_by_stream
    if parents is not None:
        parents = jnp.zeros_like(parents)
    # Keep the last spectrum for sightlines even when feedback is off.
    if book.photons is not None:
        photons = book.photons
        if model.skin_heat or stir is not None:
            prompt, reserve = photons
            photons = prompt + jnp.where(cold[..., :1] > 0., 0., reserve)
        light = photons.sum(0)/dt
        if parents is not None:
            parents = photons/dt
    elif model.interface_light and p.curve is None and fields is not None:
        thermal = U.at[:, 2].add(-cascade.energy(extra.KL))
        rho, _, P, _ = gas.primitive_gas(g, thermal).T
        hot0 = passive/U[:, :1]
        cold0 = C[..., 5:]/jnp.where(C[..., :1] > 0., C[..., :1], 1.)
        if skin is not None:
            _, Tc = cloud_skin.temperatures(C, skin, model.clouds.temperature)
        T, x, _, _ = _mixed(net, weights, P/rho, Tc, hot0, cold0, model.exchange_depth)
        photons = _cooling(p, T, P, x, spectrum=True)
        rates = photons*(book.radiation/dt)[..., None]
        light = rates.sum(axis=0)
        if parents is not None:
            parents = rates
    extra = medium.record(extra, growth=book.grow, shedding=book.loss,
                          dissolved=book.remnant[..., 0],
                          splits=book.fragment, mergers=book.coagulate,
                          mixing_loss=book.radiation, partial_loss=book.partial,
                          collision_loss=book.collision_loss,
                          projection_loss=book.projection_loss, wake=book.wake_energy,
                          dropout=book.dropout, skin_heat=retained,
                          capture_spread=0. if selective is None else book.capture_spread,
                          capture_unsampled=0. if book.capture_unsampled is None else book.capture_unsampled)
    if extra.cx_growth is not None:
        extra = extra._replace(cx_growth=book.grow.T/dt)
    if extra.beam_reserve is not None:
        slip = abs(book.hstar-book.cstar)
        reserved = abs(book.drag)/jnp.where(slip > 0., slip, jnp.inf)
        extra = extra._replace(beam_reserve=reserved.T/dt)
    ni = len(net.weight)
    if skin is None and gap is None:
        cold = matter.partition(g, cold, weights)
    if gap is not None:
        cold, V, change = _volumes(model, ambient, original, gap, extra.cloud_V, C, cold, book)
        if model.cloud_trace:
            change *= jnp.minimum(1., C[..., 0]/(model.cloud_trace*U[:, 0]))[..., None]
        peak = jnp.maximum(peak, change.max())
        extra = extra._replace(cloud_V=V)
    if model.internal is not None:
        after, cold, extra, change = internal.exchange(g, model, extra, after, cold, book, skin, radius, chi, dt)
        peak = jnp.maximum(peak, change)
    extra = extra._replace(KL=extra.KL if KL is None else book.KL,
                           surface=extra.surface if surface is None else book.surface,
                           cold=cold, retained_mass=book.retained_mass,
                           grains=material[:, ni:], interface=light, interface_by_stream=parents)
    lost = book.radiation.sum()+book.collision_loss.sum()
    if work is not None:
        after = after.at[:, 2].add(-work)
        if KL is not None or clouds.sectional:
            from .multifluid import exchange_work
            after, extra = exchange_work(grid, (g, U), after, extra, model, book.grow, book.loss)
    if clouds.sectional:
        # Settle the actual donor's energy and photons before sorting. A
        # surviving cloud can leave its bin, or fill one that dissolved.
        if model.source_fraction and jnp.ndim(heating) == 2:
            from .multifluid import deposit_heat
            heating = deposit_heat(heating, cold, model)
        after, extra, last, right, heating = events.coupled(
            grid, after, extra, model, p.medium.collisions, fields, time+.5*dt, .5*dt, heating, sort=True)
        lost += first+last
        peak = jnp.maximum(peak, 2.*jnp.maximum(left, right))
    change = jnp.maximum(peak, transfer)/model.clouds.step_fraction
    if model.molecular is not None:
        gain = (material[:, ni-1]-incoming).sum()*net.weight[-1]
        total = extra.h2_total.at[3].add(jnp.stack((gain, -gain)))
        extra = extra._replace(h2_total=total)
    return after[:, :4], material[:, :ni], extra, lost, change, heating
