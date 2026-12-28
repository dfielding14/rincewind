"""Transport, pressure forces and local exchange on the wind's moving grid."""

from dataclasses import replace
from functools import partial

import jax.numpy as jnp

from .. import bands, cascade, cold_flow, dust, flux_memory
from ..clouds import pack_moments, split_moments
from ..physics import GAMMA
from . import (buoyancy, charge, composition, entropy_mixing, families, gas, grain_budget, interface, internal,
               matter, medium, occupied, pairing, pores, response, stress)


def _carriers(p, model, g, material, mass, flow, dt):
    """Use one mass flux for the plasma and its solids, including inflow."""
    net = p.plasma
    grains = None if model is None else p.medium.grains
    ni = len(net.weight)
    width = material.shape[-1]

    def extend(row):
        if p.enrichment is None:
            return row
        # Reconstruct each total with the same minmod limiter. A mixture
        # of two source compositions then stays on their mixing line.
        return jnp.concatenate((row, matter.elements(net, grains, row)), axis=-1)

    def normalize(face, center):
        ions, grains_here = matter.unpack(net, face[:, :width], grains)
        total = ions @ net.members
        available = 1.
        if p.enrichment is not None:
            target = face[:, width:]
            available = target/(target @ composition.mass_fractions(net))[:, None]
        if grains is not None:
            available -= dust.solid(grains, net, grains_here)
            if grains.area_optics is not None:
                # Reconstruct each bin's mass. Keep its grain sizes fixed
                # inside the donor so the arriving and remaining moments
                # both represent nonnegative distributions.
                _, donor = matter.unpack(net, center[:, :width], grains)
                share = grains_here.mass/jnp.where(donor.mass > 0., donor.mass, 1.)
                pair = jnp.concatenate((share*donor.number, share*donor.area), axis=-1)
                face = face.at[:, ni+len(grains.size):width].set(pair)
        valid = jnp.all((available >= 0.) & ((total > 0.) | (available == 0.)), axis=1)
        factor = available/jnp.where(total > 0., total, 1.)
        face = face.at[:, :ni].set(ions*factor[:, net.element])
        return jnp.where(valid[:, None], face, center)

    boundary = p.reservoir
    if boundary is not None:
        fill = boundary.ions
        if grains is not None:
            fill = matter.seed(net, grains, fill, model.ambient_dust)
        boundary = boundary._replace(ions=extend(fill))
    flux = gas.advect(g, net, extend(material), mass, flow, dt, boundary, normalize=normalize)
    x = p.injected
    if x is None:
        # Copy local charges but use the specified wind depletion.
        ions = material[:, :ni]
        total = (ions @ net.members)[:, net.element]
        x = jnp.where(total > 0., ions/jnp.where(total > 0., total, 1.),
                      charge.neutral(net).astype(float))
        if model is not None and model.molecular is not None:
            # Hot ejecta copy the charge, with neutral H entirely atomic.
            x = x.at[:, 0].add(x[:, -1]).at[:, -1].set(0.)
    if p.enrichment is not None:
        x = x*p.enrichment[net.element]
    if grains is not None:
        x = matter.seed(net, grains, x, model.wind_dust)
    return flux[:, :width], x


def transport(p, model):
    """Optional composition fluxes and their element and solid mass ledgers."""
    molecular = model is not None and model.molecular is not None
    if not composition.variable(p) and not molecular:
        return None, None

    def tally(source, flux):
        out = solids = None
        if p.enrichment is not None:
            out = composition.masses(p, jnp.stack((-flux[0], flux[-1])))
        if model is not None and p.medium.grains is not None:
            solids = grain_budget.transport(p, source, flux)
        if molecular:
            i = len(p.plasma.weight)-1
            export = (flux[-1, i]-flux[0, i])*p.plasma.weight[i]
            return out, solids, export
        return out, solids

    return partial(_carriers, p, model), tally


def _thermalize(model, mass, extra, dt):
    """Advance delayed transfer on either side of all stirring and transport."""
    KL, stages, heat = bands.decay(model, mass, extra.KL, extra.stages, dt)
    if model.flux_memory:
        extra = extra._replace(J=flux_memory.decayed(extra.J, extra.KL, KL))
    return medium.record(extra, dissipated=heat)._replace(KL=KL, stages=stages)


def _carry_stages(model, extra, transfer):
    if extra.stages is None:
        return extra
    F = stress.channels(model, extra.KL, transfer)
    f = bands.mix(extra.stages, extra.KL[:, ::2], F, model.flux_memory)
    return extra._replace(stages=f)


def _cascade(model, g, U, h, new, stages, extra, mass, power, dt, tensor=None):
    """Two-stage adiabatic transport, direct stellar stirring and dissipation."""
    mid, u, flow, flow2, *wake = stages
    source = .5*dt*power*model.fraction
    before = extra.KL+cascade.inject(g.source*source, model.length, separate=model.separate_wakes)
    entropy = extra.J.shape[1] in (1, 2)
    if entropy:
        J = entropy_mixing.dilute(extra.J, extra.KL, before, axial=extra.axial)
        J = flux_memory.passive(J, U[:, 0], u[:, 0], dt*flow, dt*flow2)
    f = extra.stages
    if wake:
        kl, axial, export = wake[:3]
        if f is not None:
            f = wake[3]
        work = (cascade.energy(kl)-cascade.energy(before)).sum()+export
    else:
        axial = None
        if f is not None:
            f = bands.deposit(f, before, g.source*source, 0)
        kl, e1, w1, *a = cascade.advect(g, U, before, flow, dt, mid.volume,
                                        reservoir=True, stages=f)
        kl, e2, w2, *b = cascade.advect(mid, u, kl, flow2, dt, h.volume, (g, U, before),
                                        added_mass=dt*mid.source*mass, reservoir=True,
                                        stages=a[0] if a else None, initial_stages=f)
        if b:
            f = b[0]
        work, export = .5*(w1+w2), .5*(e1[0]+e2[0])
    added = .5*dt*mass*(g.source+mid.source)
    drag_heat = 0.
    if model.ejecta_drag:
        kl, drag_heat = cascade.mix_ejecta(model, kl, U[:, 0], new[:, 0], added)
    advected = kl
    kl += cascade.inject(mid.source*source, model.length, separate=model.separate_wakes)
    if entropy:
        J = entropy_mixing.dilute(J, advected, kl, axial=axial)
    if f is not None:
        f = bands.deposit(f, kl, mid.source*source, 0)
    fraction = jnp.where((g.source+mid.source)*power > 0., model.fraction, 0.)
    if wake:
        kl, axial, limited = stress.pressure_limit(
            g, U, extra.KL, extra.axial, h, new, kl, axial, fraction)
        axial = stress.relax(tensor, model, new[:, 0], kl, axial, dt)
    else:
        kl, limited = cascade.pressure_limit((g, U, extra.KL), (h, new, kl), fraction)
    before = kl
    mixing_work = 0.
    moved = None
    if entropy:
        new, kl, J, _, mixing_work, heat, *direction = entropy_mixing.step(
            model, h, new, kl, J, dt, axial=axial)
        if direction:
            axial = direction[0]
            mixing_work = mixing_work.sum()  # Directional strain work is summed over cells.
        extra = extra._replace(J=J)
    elif model.flux_memory:
        J = flux_memory.advect(extra.J, U[:, 0], u[:, 0], dt*flow, dt*flow2, added)
        if model.ejecta_drag:
            J = flux_memory.pressure_limit(J, advected, drag_heat)
        J = flux_memory.pressure_limit(J, kl, limited)
        if extra.log_open is None:
            new, kl, J, moved, heat = flux_memory.step(model, h, new, kl, J, dt, axial=axial)
        else:
            # Apply the fluxes after adiabatic transport in the open area.
            heat = 0.
            z = pores.advect(extra.log_open, U[:, 0], u[:, 0], new[:, 0], dt*flow, dt*flow2)
            extra = extra._replace(log_open=z)
        extra = extra._replace(J=J)
    else:
        new, kl, moved, heat = cascade.step(model, h, new, kl, dt)
    if axial is not None and model.mixing and moved is not None:
        axial = stress.mix(model, new[:, 0], before, axial, moved, dt)
    if f is not None:
        f = jnp.where(before[:, ::2, None] > 0., f, 0.)
        extra = extra._replace(KL=before, stages=f)
        if model.mixing and moved is not None:
            extra = _carry_stages(model, extra, moved)
    extra = medium.record(extra, dissipated=heat+drag_heat, ejecta_drag=drag_heat,
                          stellar_K=2*source, eddy_limited=limited,
                          eddy_work=work+mixing_work, eddy_export=export, entropy_work=mixing_work)
    return new, extra._replace(KL=kl, axial=axial)


def _pressure(g, before, U, C, extra, model):
    if model.turbulence is not None and not model.displacement:
        KL = buoyancy.eddies(g, before, U, extra.KL)
        extra = medium.record(extra, eddy_work=cascade.energy(KL-extra.KL))
        extra = extra._replace(KL=KL)
        if model.turbulence.flux_memory:
            # At fixed density, sigma*(e, k, kL) scales as (P^1.5, P^1.5, P).
            ratio = (buoyancy.pressure(g, U)/buoyancy.pressure(g, before))[:, None]
            J = (extra.J*ratio).at[:, :2].multiply(jnp.sqrt(ratio))
            extra = extra._replace(J=J)
    if extra.cloud_V is not None:
        return U, extra._replace(cold=C)
    cold = matter.partition(g, C, model.layers)
    if model.internal is not None:
        extra = internal.pressure(extra, cold, model.layers)
    return U, extra._replace(cold=cold)


def _eddy_work(g, U, extra, old_volume):
    """Preserve the entropy of diffuse eddies at their new intrinsic volume."""
    hot, _ = occupied.intrinsic(g, U, extra.cold, True, extra.cloud_V)
    KL = cascade.adiabatic(extra.KL, old_volume/hot.volume)
    return medium.record(extra, eddy_work=cascade.energy(KL-extra.KL))._replace(KL=KL)


def compress(g, U, extra, previous, model, *, initial=None):
    """Balance pressure work, optionally during a fixed-mass heat deposit."""
    if model.clouds is None:
        return U, extra
    if extra.cloud_V is not None:
        new, C = response.work(g, U, extra.cold, extra.cloud_V, model.layers, model.displacement)
    elif model.displacement:
        C = extra.cold
        ratio = buoyancy.pressure(g, occupied.full(g, U, C, True))/previous
        z, mean = occupied.factors(ratio)
        if initial is not None:
            H = matter.layers(initial.cold[..., 5:], model.layers)[..., -1]
            trial = matter.layers(C[..., 5:], model.layers)[..., -1]
            work = (z-1.)[:, None]*H + (mean-1.)[:, None]*(trial-H)
            C = internal.shift(C, work, model.layers)
            if model.internal is not None:
                density = ratio[:, None]*H/jnp.where(trial+work > 0., trial+work, 1.)
                K = initial.cloud_K*density**(GAMMA-1.)
                extra = medium.record(extra, internal_work=K-extra.cloud_K)._replace(cloud_K=K)
            U, extra = U.at[:, 2].add(-work.sum((0, 2))), extra._replace(cold=C)
            if model.turbulence is not None:
                volume = g.volume-occupied.BETA*H.sum((0, 2))/previous
                extra = _eddy_work(g, U, extra, volume)
            return U, extra
        work = matter.enthalpy(g, C)*(z-1.)
        new, C = U.at[:, 2].add(-work.sum(0)), C.at[..., 2].add(work)
    else:
        new, C, _ = buoyancy.compress(g, U, extra.cold, previous)
    return _pressure(g, U, new, C, extra, model)


def exchange_work(g, original, U, extra, model, growth, shedding):
    """Withdraw the donor's share of hot volume before compressing its eddies."""
    hot, E = original
    U, extra = compress(g, U, extra, buoyancy.pressure(hot, E), model)
    if model.turbulence is None:
        return U, extra
    keep = 1.-growth.sum(0)/(E[:, 0]+.5*shedding.sum(0))
    return U, _eddy_work(g, U, extra, keep*hot.volume)


def _mix_eddies(model, g, U, extra, dt):
    """Move heat and K through open faces with work during the transfer."""
    law, mass = model.turbulence, U[:, 0]
    hot, E = occupied.intrinsic(g, U, extra.cold, True, extra.cloud_V)
    P = buoyancy.pressure(hot, E)
    KL, first = cascade.decay(law, mass, extra.KL, .5*dt)
    opened = occupied.open_area(g, hot)
    if law.flux_memory:
        J = flux_memory.decayed(extra.J, extra.KL, KL)
        alpha = hot.volume/g.volume
        k, length = cascade.fields(mass, KL)
        lag = pores.lag(model.displacement, g, hot, E, extra.cold, extra.cloud_V, k)
        z = pores.relax(law.mixing, lag, extra.log_open, alpha, k, length, dt)
        _, mixed, J, flux = flux_memory._transport(law, opened, E, KL, J, dt, None,
                                                   offset=jnp.log(alpha)-z)
        extra = extra._replace(J=J, log_open=z)
    else:
        flux, mixed = cascade.diffuse(law, opened, E, KL, dt)
    extra = _carry_stages(law, extra, flux)
    Q = -jnp.diff(flux.sum(1))
    weight = (occupied.heat_weight(P, g.volume, hot.volume, Q)
              if extra.cloud_V is None else jnp.ones_like(Q))
    # Each population receives its share of the reversible work.
    K = mixed[:, ::2]
    work = (weight-1.)[:, None]*(K-KL[:, ::2])
    KL = mixed.at[:, ::2].add(work)
    KL = KL.at[:, 1::2].multiply(1.+work/jnp.where(K > 0., K, 1.))
    extra = medium.record(extra, eddy_work=work)._replace(KL=KL)
    U, extra = compress(g, U.at[:, 2].add(Q), extra, P, model, initial=extra)
    KL, last = cascade.decay(law, mass, extra.KL, .5*dt)
    if law.flux_memory:
        extra = extra._replace(J=flux_memory.decayed(extra.J, extra.KL, KL))
    return U, medium.record(extra, dissipated=first+last)._replace(KL=KL)


def _displaced_eddies(model, g, s, h, U, stages, predict, extra, mass, power, dt):
    """Transport adiabatic invariants in the diffuse volumes of both stages."""
    old, before = occupied.intrinsic(g, s.U, s.medium.cold, True, s.medium.cloud_V)
    mid, u, flow, flow2 = stages
    if extra.cloud_V is not None:
        mid, u = predict(mid, u, physical=True)
    else:
        mid, u = occupied.interior(mid, u, predict(mid))
    hot, E = occupied.intrinsic(h, U, extra.cold, True, extra.cloud_V)
    law = model.turbulence
    stirring = law
    if law.mixing and not law.flux_memory:
        stirring = replace(law, decay=0., growth=0., mixing=0.)
    _, extra = _cascade(stirring, old, before, hot, E, (mid, u, flow, flow2),
                        extra, mass, power, dt)
    if law.mixing:
        return _mix_eddies(model, h, U, extra, dt)
    return U, extra


def viscous(g, U, extra, dt, model):
    """Heat each phase with the kinetic energy dissipated by its stress."""
    C = extra.cold
    P = buoyancy.pressure(g, occupied.full(g, U, C, True, extra.cloud_V))
    dp, kinetic, heat, wall = occupied.stress(g, U, C, dt*model.displacement.viscosity)
    U = U.at[:, 1].add(dp[0]).at[:, 2].add(kinetic[0]+heat[0])
    C = C.at[..., 1].add(dp[1:]).at[..., 2].add(kinetic[1:])
    C = internal.shift(C, heat[1:, :, None]*jnp.asarray(model.layers), model.layers,
                       fixed_volume=extra.cloud_V is not None)
    new = extra._replace(cold=C, viscous_heat=extra.viscous_heat+heat.sum(1))
    U, new = compress(g, U, new, P, model, initial=extra)
    change = (GAMMA-1.)*heat.sum(0)/(P*g.volume)
    if extra.cloud_V is not None:
        open_volume = g.volume-extra.cloud_V.sum((0, 2))
        change = jnp.maximum(change, (GAMMA-1.)*heat[0]/(P*open_volume))
    return U, new, wall.sum(), change.max()


def kick(g, U, extra, dt, model, *, pressure=None):
    if model.clouds is None:
        return U, extra
    if extra.cloud_V is not None:
        if model.displacement and pressure is None:
            pressure = buoyancy.pressure(g, occupied.full(g, U, extra.cold, True, extra.cloud_V))
        new, C = response.kick(g, U, extra.cold, extra.cloud_V, dt, pressure=pressure)
    else:
        proxy = occupied.full(g, U, extra.cold, model.displacement)
        new, C, _ = buoyancy.kick(g, proxy, extra.cold, dt)
        if model.displacement:
            new = new.at[:, 2].set(U[:, 2])
    return _pressure(g, U, new, C, extra, model)


def wave_limit(p, opt, g, s, motion):
    clouds = opt.medium.clouds
    if clouds is None:
        return jnp.inf
    C = s.medium.cold
    linear = opt.medium.cloud_advection == "linear"
    limit = cold_flow.wave_limit_grid(C, g, motion, opt.cfl, linear=linear)
    if clouds.mdot:
        source = cold_flow.injection(clouds, g, p.medium.radius, geometry=opt.geometry)
        injected = cold_flow.wave_limit_grid(source, g, motion, opt.cfl, linear=linear)
        limit = jnp.minimum(limit, injected)
    V = s.medium.cloud_V
    proxy = occupied.full(g, s.U, C, opt.medium.displacement, V)
    if opt.medium.displacement:
        signal = flux_memory.SIGNAL if s.medium.log_open is not None else 1.
        crossing = occupied.crossing(g, s.U, C, motion, V, signal=signal)
        limit = jnp.minimum(limit, opt.cfl*crossing)
    if V is not None:
        return jnp.minimum(limit, opt.cfl*response.limit(g, proxy, C, V))
    return jnp.minimum(limit, opt.cfl*buoyancy.limit(g, proxy, C))


def split_heat(src, cold, layers, dt):
    """Return the transport source, reserved heat [erg] and peak mass fraction."""
    hot = matter.layers(src[..., 5:], layers)
    old = matter.layers(cold[..., 5:], layers)
    mass = cold[..., 0]
    rate = src[..., 0]/jnp.where(mass > 0., mass, 1.)
    # Transport enough heat to match the existing specific enthalpy.
    # Give a new stream or a cooler source its full launch enthalpy.
    reserve = jnp.maximum(hot[..., -1] - old[..., -1]*rate[..., None], 0.)
    reserve = jnp.where((mass > dt*src[..., 0])[..., None], reserve, 0.)
    total = reserve.sum(-1)
    fraction = jnp.where(total > 0., dt*rate, 0.)
    hot = hot.at[..., -1].add(-reserve)
    src = src.at[..., 5:].set(hot.reshape(src[..., 5:].shape))
    src = src.at[..., 2].add(-total)
    heat = dt*matter.flatten(reserve)
    return src, jnp.column_stack((jnp.zeros(len(heat)), heat)), fraction.max()


def deposit_heat(heating, C, model):
    """Redirect deferred launch heat only if a stream no longer exists."""
    heat = matter.streams(heating[:, 1:], model.layers)
    gone = C[..., :1] == 0.
    if model.stripped is not None:
        ratios = model.stripped.ratios
        n = ratios.parents(len(C))
        moved = jnp.where(gone[:n], heat[:n], 0.)
        heat = jnp.concatenate((heat[:n]-moved, heat[n:]+ratios.share(moved)))
    returned = jnp.where(gone, heat, 0.)
    diffuse = heating[:, 0]+returned.sum((0, 2))
    return jnp.column_stack((diffuse, matter.flatten(heat-returned)))


def disperse(g, U, ions, extra, model, time, dt):
    """Disperse families over a half-step and record the change in count."""
    extra, splits, loss, peak = families.advance(g, U, ions, extra, model, time, dt)
    extra = medium.record(extra, splits=splits, projection_loss=loss)
    return extra, 2.*peak


def hydro(p, opt, s, dt, mass, power, move):
    """Advance all reservoirs before the shared radiation and chemistry solve."""
    g, net, model = p.grid, p.plasma, opt.medium
    extra = s.medium
    if model.breakup is not None:
        extra, opening_peak = disperse(g, s.U, s.ions, extra, model, s.time, .5*dt)
    if model.cascade_delay:
        law = model.turbulence
        extra = _thermalize(law, s.U[:, 0], extra, .5*dt)
        model = replace(model, turbulence=replace(law, decay=0., growth=0.))
    U, extra = kick(g, s.U, extra, .5*dt, model)
    x = jnp.concatenate((s.ions, extra.grains), axis=1)
    carriers, tally = transport(p, model)
    wake = None
    if extra.axial is not None:
        t = model.turbulence
        axial = stress.relax(model.stress, t, U[:, 0], extra.KL, extra.axial, dt)
        extra = extra._replace(axial=axial)
        stir = cascade.inject(g.source*(.5*dt*power*t.fraction), t.length, separate=True)
        wake = extra.KL+stir, axial
        if extra.stages is not None:
            wake += (bands.deposit(extra.stages, wake[0], stir[:, 0], 0),)
    lost = peak = heating = 0.
    streams = None
    if model.clouds is not None:
        src = cold_flow.injection(model.clouds, g, p.medium.radius, geometry=opt.geometry)
        scale = p.medium.cloud_scale
        if scale is not None:
            src *= jnp.interp(s.time+.5*dt, p.history[0], scale)
        src = medium.populate(p.medium, model.layers, g, src)
        supplied = dt*matter.inventory(net, src, model.layers)
        if model.source_fraction:
            C = extra.cold
            thermal = C if model.internal is None else internal.shift(C, -GAMMA*extra.cloud_K, model.layers)
            src, heating, injected = split_heat(src, thermal, model.layers, dt)
        if model.internal is not None:
            launch = model.internal.injection(src[..., 0], model.layers)
            src = internal.shift(src, GAMMA*launch, model.layers)
        if model.displacement:
            if model.response is None:
                streams = occupied.prepare(g, extra.cold, matter.enthalpy(g, src).sum(0), dt)
            else:
                proxy = occupied.full(g, s.U, s.medium.cold, True, s.medium.cloud_V)
                P = buoyancy.pressure(g, proxy)
                source = matter.layers(src[..., 5:], model.layers)[..., -1].sum(-1)
                if model.source_fraction:
                    source += matter.streams(heating[:, 1:], model.layers).sum(-1)/dt
                streams = occupied.stages(g, U, extra.cold, extra.cloud_V, src, source, P, dt)
    h, ok, new, x, added, out, boost, stages, *budget = gas.step(
        g, net, U, x, dt, mass, power, p.injected, opt.comoving, move, p.reservoir,
        carriers=carriers, stages=True, tally=tally, streams=streams, wake=wake)
    element_out, solids, *molecular = budget[0] if budget else (None, None)
    if solids is not None:
        supply, in0, in1, out0, out1 = solids
        extra = grain_budget.record(extra, phase=0, injected=supply, inner_inflow=in0,
                                    outer_inflow=in1, inner_outflow=out0, outer_outflow=out1)
    ni = len(net.weight)
    ions, extra = x[:, :ni], extra._replace(grains=x[:, ni:])
    if model.turbulence is not None and not model.displacement:
        new, extra = _cascade(model.turbulence, g, U, h, new, stages, extra, mass, power, dt, model.stress)
    if model.clouds is not None:
        if solids is not None:
            supply = dt*grain_budget.layers(p, src[..., 5:]).sum((0, 1))
        added += supplied
        C = extra.cold
        if model.internal is not None:
            added = added.at[2].add(GAMMA*dt*launch.sum())
            extra = medium.record(extra, internal_launch=dt*launch)
        if model.response is not None:
            P = streams[0].pressure if model.displacement else buoyancy.pressure(g, s.U)
            V = response.volume(src, model.layers, P)
            if model.source_fraction:
                # Launch at the original volume and defer only physical heat.
                reserve = response.BETA*matter.streams(heating[:, 1:], model.layers)/dt
                V += reserve/P[:, None]
                src = src.at[..., 2].add(reserve.sum(-1))
                heating /= GAMMA
            if model.displacement:
                launch_change = dt*V.sum((0, 2))/(streams[0].opening*g.volume)
            C = jnp.concatenate((C, extra.cloud_V), axis=-1)
            src = jnp.concatenate((src, V), axis=-1)
        if model.internal is not None:
            src = jnp.concatenate((src, launch), axis=-1)
            C = jnp.concatenate((C, extra.cloud_K), axis=-1)
        if model.breakup is not None:
            src = jnp.concatenate((src, jnp.zeros_like(src[..., :1])), axis=-1)
            C = jnp.concatenate((C, extra.opening[..., None]), axis=-1)
        C = pack_moments(C, model.clouds, extra._asdict())
        src = pack_moments(src, model.clouds)
        result = cold_flow.transport_grid(C, g, h, dt, src, hc=None, sink=g.edge[0] > 0.,
                                          source_phi=g.phi, faces=tally is not None,
                                          linear=model.cloud_advection == "linear")
        ok &= result.ok
        C, moments = split_moments(result.C, model.clouds, projected=True)
        extra = extra._replace(**moments)
        if model.breakup is not None:
            extra = extra._replace(opening=C[..., -1])
            C = C[..., :-1]
        result = result._replace(C=C, outward=result.outward[..., :C.shape[-1]])
        if model.internal is not None:
            n = len(model.layers)
            extra = medium.record(extra, internal_export=result.outward[..., -n:])
            extra = extra._replace(cloud_K=result.C[..., -n:])
            result = result._replace(C=result.C[..., :-n], outward=result.outward[..., :-n])
        if model.response is not None:
            n = len(model.layers)
            extra = extra._replace(cloud_V=result.C[..., -n:])
            result = result._replace(C=result.C[..., :-n], outward=result.outward[..., :-n])
        added = added.at[1].add(result.force)
        export = matter.inventory(net, result.outward, model.layers)
        if molecular:
            supply_h2 = dt*pairing.cold(net, model.layers, src[..., :result.C.shape[-1]])
            export_h2 = pairing.cold(net, model.layers, result.outward)
            total = extra.h2_total.at[1, 1].add(supply_h2)
            total = total.at[2].add(jnp.stack((molecular[0], export_h2)))
            extra = extra._replace(h2_total=total)
        if element_out is not None:
            row = matter.layers(result.outward[:, 5:], model.layers)
            element_out += composition.masses(p, row[..., :-1].sum(1))
        if solids is not None:
            inner, outer = grain_budget.layers(p, result.outward[:, 5:])
            extra = grain_budget.record(extra, phase=1, injected=supply,
                                        inner_outflow=inner, outer_outflow=outer)
        extra = extra._replace(cold=result.C, cloud_out=extra.cloud_out+export)
        extra = medium.record(extra, stream_loss=result.merged, gravity_error=result.gravity_error)
        P = streams[1](*stages[:2]).pressure if model.displacement and model.response else None
        new, extra = kick(h, new, extra, .5*dt, model, pressure=P)
        proxy = occupied.full(g, s.U, s.medium.cold, model.displacement, s.medium.cloud_V)
        previous = buoyancy.pressure(g, proxy, at=None if move is None else h.center)
        new, extra = compress(h, new, extra, previous, model)
        eddies = model.displacement and model.turbulence is not None
        if eddies:
            new, extra = _displaced_eddies(model, g, s, h, new, stages, streams[1], extra,
                                          mass, power, dt)
        previous = buoyancy.pressure(h, occupied.full(h, new, extra.cold, model.displacement, extra.cloud_V))
        new, ions, extra, lost, peak, heating = interface.exchange(
            p, opt, h, new, ions, extra, s.time, dt, heating)
        if model.displacement and model.response is not None:
            peak = jnp.maximum(peak, launch_change.max()/model.clouds.step_fraction)
        if model.breakup is not None:
            # Fixed populations keep their counts until dissolution.
            extra = extra._replace(opening=jnp.where(extra.cold[..., 4] > 0., extra.opening, 0.))
            peak = jnp.maximum(peak, opening_peak)
        # With displacement, exchange applies pressure work before sorting
        # the donors and after each heated merger. Do not apply it again.
        if not (eddies or (model.displacement and model.clouds.sectional)):
            new, extra = compress(h, new, extra, previous, model)
        if model.displacement:
            new, extra, wall, change = viscous(h, new, extra, dt, model)
            added = added.at[1].add(wall)
            peak = jnp.maximum(peak, change/model.clouds.step_fraction)
        if model.source_fraction:
            heating = deposit_heat(heating, extra.cold, model)
            peak = jnp.maximum(peak, injected/model.source_fraction)
    if model.cascade_delay:
        extra = _thermalize(law, new[:, 0], extra, .5*dt)
    return h, ok, new, ions, added, out, boost, extra, lost, peak, heating, element_out
