"""Local, geometry-independent hot–cold transfers in any consistent units."""

from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import cascade, cloud_internal, cloud_skin, cold_flow, kinetic
from .cloud_laws import Dutta25, FB22Net, MixingParcel, TurbulentInterface
from .clouds import (RadiatingRates, Sizes, TEMPERATURE_RTOL, _coupled, coupled_rates, local,
                     pack_moments, retained_fraction, sphere_measure, split_moments)
from .physics import GAMMA
from .riemann import primitive

CP = GAMMA/(GAMMA-1)


class Ledger(NamedTuple):
    """Integrated gross transfers. Losses are positive, impulses signed."""

    hot: jax.Array
    grow: jax.Array
    loss: jax.Array
    drag: jax.Array
    radiation: jax.Array
    radius: jax.Array
    hstar: jax.Array
    cstar: jax.Array
    remnant: jax.Array
    fragment: jax.Array
    coagulate: jax.Array
    collision_loss: jax.Array
    projection_loss: jax.Array
    dropout: jax.Array
    wake_energy: jax.Array
    KL: jax.Array | None
    surface: jax.Array | None
    partial: jax.Array
    received: jax.Array | None = None
    work: jax.Array | None = None  # signed drag work and prompt slip heating
    cloud_K: jax.Array | None = None
    volume_credit: jax.Array | None = None  # (P_external-P_cloud) V per layer
    retained_mass: jax.Array | None = None  # surviving launch material
    photons: jax.Array | None = None  # optional integrated photon counts
    stirring: jax.Array | None = None  # portion of radiation available to a surviving cloud
    eddy_enthalpy: jax.Array | None = None  # midpoint eddy loss in occupied volumes
    passage: jax.Array | None = None   # exposed and eroded solids by donor and material
    capture_spread: jax.Array | None = None  # capture slip energy in resolved cloud velocities
    capture_unsampled: jax.Array | None = None  # surviving gain with no supported trial blend
    surface_heat: jax.Array | None = None  # thermal part of a split cloud energy deposit
    carried: jax.Array | None = None  # random enthalpy advected into cloud layers

    @property
    def eddy_loss(self):
        """Prompt cooling from diffuse eddies, including pressure work."""
        return self.dropout if self.eddy_enthalpy is None else self.eddy_enthalpy


def _sum_classes(y):
    """Sum a scalar shell field over its optional leading class axis."""
    return y.sum(0) if y.ndim == 2 else y


def _launch_mass(model):
    if isinstance(model.mass, Sizes):
        return jnp.asarray(model.mass.masses)[:, None]
    return model.mass


def frequency(q, Mh, C, r, hc, counts=None, skin=None):
    """Bound gross changes in mass and number, slip damping and hot heating."""
    slip = q[:, 1] - cold_flow.velocity(C)
    Mc = jnp.where(C[..., 0] > 0., C[..., 0], 1.)
    inertia = r.grow+r.loss + abs(r.drag)/jnp.where(slip != 0., abs(slip), 1.)
    e = q[:, 2]/((GAMMA-1)*q[:, 0])
    heat = r.loss*(hc + .5*slip**2) + r.drag*slip + r.partial
    freq = jnp.maximum(_sum_classes(inertia)/Mh + inertia/Mc, _sum_classes(GAMMA*r.grow+heat/e)/Mh)
    if skin is not None:
        freq = jnp.maximum(freq, (r.grow+r.loss)/Mc/skin[-1])
    if isinstance(r, RadiatingRates):
        # Near equilibrium the temperature difference can decay much
        # faster than the total thermal energy.
        gap = e-hc/GAMMA
        damping = r.partial/jnp.where(gap > 0., gap, 1.)
        freq = jnp.maximum(freq, _sum_classes(damping)/Mh)
    if counts is not None:
        number = (counts.fragment+counts.coagulate)/jnp.where(C[..., 4] > 0., C[..., 4], 1.)
        freq = jnp.maximum(freq, jnp.maximum(number, counts.frequency))
    return freq.max()


def change_number(C, dt, counts, model):
    """Apply the gross changes to N with the already updated cold mass."""
    add, remove = dt*counts.fragment, dt*counts.coagulate
    if hasattr(model.population, "limit_fragment"):
        # Mergers in the same update make room for breakup at the mass cutoff.
        remaining = jnp.maximum(C[..., 4] - remove, 0.)
        limited = model.population.limit_fragment(add, C[..., 0], remaining, model)
        add = jnp.where((0. <= limited) & (limited <= add), limited, jnp.nan)
    return C.at[..., 4].add(add-remove), add, remove


def _condensation(Mh, Th, Tc, hh, slip, predicted, transfer, partial):
    """Limit pure growth and integrate hot donor enthalpy (docs/cloud-events.md)."""
    g, l, d = predicted  # Initial rates times dt/2
    G, L, D = transfer   # Midpoint rates times dt
    # Recovering comoving velocities can introduce roundoff in stripping and
    # drag. Require negligible heating at both stages and keep all fluxes.
    heat = (2*l+L)*(Tc + slip**2) + (2*abs(d)+abs(D))*abs(slip)
    pure = _sum_classes(heat) <= TEMPERATURE_RTOL * _sum_classes(2*g+G)*Tc
    pure &= _sum_classes(partial) == 0.
    # Crossing the switch in the predictor would erase the entire transfer.
    # Include the equality tolerance on Tc and the mixed cooling threshold.
    stopped = (_sum_classes(G) == 0.) & (hh <= CP*Tc*(1.+4*TEMPERATURE_RTOL))
    trial = jnp.where(stopped, 2*g, G)
    # Th scales as Mh^(gamma-1). For gamma=5/3 factor 1-(Tc/Th)^(3/2)
    # to keep small temperature differences accurate.
    t = jnp.maximum(Th, Tc)
    r = jnp.sqrt(Tc/t)
    limit = Mh*((t-Tc)/t)*(1.+r+r*r)/(1.+r)
    if G.ndim == 2:
        # Share the available donor mass in proportion to the requested growth.
        total = _sum_classes(trial)
        limit = trial*(jnp.minimum(total, limit)/jnp.where(total > 0., total, 1.))
    G = jnp.where(pure, jnp.minimum(trial, limit), G)
    request = _sum_classes(trial)
    used = jnp.where(pure & (request > 0.), _sum_classes(G)/jnp.where(request > 0., request, 1.), 1.)
    # Mean donor enthalpy = Th/(gamma-1) * (1-s^5)/(1-s^3).
    # Cancel 1-s analytically so zero (or tiny) G needs no special case.
    remain = 1.-_sum_classes(G)/Mh
    s = jnp.cbrt(remain)
    mean = Th/(GAMMA-1) * (1. + remain*(1.+s)/(1.+s+s*s))
    return G, jnp.where(pure, jnp.maximum(mean, CP*Tc), hh), used


def _thermal_cost(Tc, hh, slip, G, L, D, hc, wake, partial):
    """Decrease in hot thermal energy above the cloud temperature."""
    incoming = Tc if hc is None else hc-Tc/(GAMMA-1)
    cost = G*(hh-Tc/(GAMMA-1)) - L*(incoming+.5*slip**2) - D*slip
    if wake is not None:
        cost += wake.energy(slip, L, D)
    return _sum_classes(cost+partial)


def _mixed_stop(excess, Tc, hh, Mh, Mc, vh, vc, G, L, D, hc, wake, partial, thermal=None, credit=None):
    """Find the fraction of mixed exchange that leaves the gas at Tc."""
    def cost(f):
        _, _, hot, cold = _donors(Mh, Mc, f*G, f*L, f*D, vh, vc, 0., 0.)
        returned = 0. if credit is None else _sum_classes(credit(f*G, f*L))
        if thermal is None:
            return f*_thermal_cost(Tc, hh, hot-cold, G, L, D, hc, wake, partial) - returned
        # Peeling can uncover hotter or colder gas. Credit the actual
        # stripped heat and stop at the final skin temperature.
        shed, final = thermal(f*G, f*L)
        active = (G > 0.) | (L > 0.) | (partial > 0.)
        target = jnp.max(jnp.where(active, final/CP, 0.), axis=0)
        shift = (Mh-f*_sum_classes(G-L))*(target-Tc)/(GAMMA-1.)
        return f*_thermal_cost(Tc, hh, hot-cold, G, L, D, shed, wake, partial) + shift - returned

    stop = (excess > 0.) & (cost(1.) > excess+64*jnp.finfo(Mh.dtype).eps*Mh*Tc)

    def limit():
        # A fraction 2^-36 of a substep is below the temperature tolerance.
        def bisect(i, f):
            trial = f + 2.**(-1-i)
            return jnp.where(cost(trial) > excess, f, trial)

        f = jax.lax.fori_loop(0, 36, bisect, jnp.zeros_like(Mh))
        f = jnp.where(stop, f, 1.)
        return f*G, f*L, f*D, f

    return jax.lax.cond(stop.any(), limit, lambda: (G, L, D, jnp.ones_like(Mh)))


def _transfer(Mh, Mc, G, L):
    """Solve the momentum and tracer exchange for one shared hot donor per shell.

    For either phase v* = v + (delta P - v delta M)/a, with
    a = M' + sqrt(M M'). This yields delta K = v* delta P - v*² delta M/2.
    Eliminate the cold v* from delta P_i = G_i vh* - L_i vc_i* + D_i.
    """
    dm = G-L
    hot = Mh-_sum_classes(dm)
    ah = hot + jnp.sqrt(Mh)*jnp.sqrt(hot)
    ac = (Mc+dm) + jnp.sqrt(Mc)*jnp.sqrt(Mc+dm)
    factor = 1./(1.+L/ac)
    denominator = ah + _sum_classes(factor*G)

    def transfer(h, c, impulse):
        recoil = factor*(L*(1.-dm/ac)*(h-c) + impulse)
        hstar = h - _sum_classes(recoil)/denominator
        cstar = c + (G*(hstar-c) + impulse)/(ac+L)
        return G*hstar - L*cstar + impulse, hstar, cstar

    return transfer


def _donors(Mh, Mc, G, L, D, vh, vc, zh, zc):
    transfer = _transfer(Mh, Mc, G, L)
    dp, hstar, cstar = transfer(vh, vc, D)
    dw, _, _ = transfer(zh, zc, 0.)
    return dp, dw, hstar, cstar


def _gas(U, volume, phi, KL):
    if KL is not None:
        U = U.at[:, 2].add(-cascade.energy(KL))
    u = U/volume[:, None]
    gas = u[:, :3].at[:, 2].add(-u[:, 0]*phi)
    return jnp.column_stack((primitive(gas, GAMMA), u[:, 3:]/u[:, :1]))


def cloud_temperature(C, phi, model):
    """Cloud P/rho [erg/g] from enthalpy, with a placeholder for empty bins."""
    M = C[..., 0]
    h = C[..., 2]/jnp.where(M > 0., M, 1.) - phi - .5*cold_flow.velocity(C)**2
    return jnp.where(M > 0., h/CP, model.temperature)


def _fields(fields, mass, KL, wake):
    if KL is None:
        if wake is not None:
            raise ValueError("A wake requires hot eddy energy and its length moment")
        return fields
    k = cascade.energy(KL)/mass

    def supplied(s):
        length = cascade.cloud_length(KL, s.radius)
        values = dict(sigma=jnp.sqrt(2.*k), driving_length=length)
        if fields is not None:
            eddies = {key: jnp.broadcast_to(value, s.M.shape) for key, value in values.items()}
            values.update(fields(s._replace(**eddies)))
        if wake is not None:
            values["inv_mix"] = wake.mixing(s.radius, values.get("inv_mix", s.inv_mix), k, length)
        return values
    return supplied


def _eddies(KL, wake, M, G, L, D, slip, radius):
    """Deposit wake power, returning the unresolved energy lost to condensation."""
    zero = jnp.zeros_like(G)
    if KL is None:
        return None, zero, zero
    if wake is None:
        source, stored = jnp.zeros_like(KL), zero
    else:
        deposit = wake.source(radius, slip, L, D)
        source = deposit.sum(0) if G.ndim == 2 else deposit
        if KL.shape[1] == 4:
            source = jnp.column_stack((jnp.zeros_like(source), source))
        stored = deposit[..., 0]
    # Shed and deposit half, condense at that concentration, then add the rest.
    donor = (KL+.5*source)/(M+.5*_sum_classes(L))[:, None]
    return KL+source-_sum_classes(G)[:, None]*donor, G*cascade.energy(donor), stored


def _pressure(q, volume, KL, confinement):
    if confinement and KL is not None:
        return q[:, 2]+(GAMMA-1)*cascade.energy(KL)/volume
    return None


def _surface(model, excess, s, C, dt, G, L):
    """Grow interface area, diluting it by growth and eroding it by stripping."""
    if not model.stretching:
        return None
    drive = dt*model.law.stretch_rate(s, G, L)
    damping = (G/3.+L)/jnp.where(s.M > 0., s.M, 1.)
    if hasattr(model.law, "shape_decay"):
        damping += dt*model.law.shape_decay(s)
    # Integrate dx/dt = drive - damping*x at frozen stage coefficients.
    mean = jnp.where(damping > 0., -jnp.expm1(-damping)/jnp.where(damping > 0., damping, 1.), 1.)
    return sphere_measure(C)*(1.+excess*jnp.exp(-damping)+mean*drive)


def _retained_mass(R, M, G, L, after):
    """Remove launch material uniformly, even with layered surface chemistry."""
    # dR/dt = -L R/[M+(G-L)t] over a unit step with frozen gross fluxes.
    # Use the bulk survival factor. Recondensation never adds to R.
    kept = cloud_internal.retained(R[..., None], M, G, L, skin=None)[..., 0]
    return jnp.minimum(kept, after)


def _exchange_once(U, C, q, dt, phi, model, cooling, time, geom, fields, KL, wake,
                   confinement, track=None):
    """Midpoint gross exchange of momentum, enthalpy and passive inventories."""
    rho, vh, p, zh = q[:, :4].T
    Mh, Mc = U[:, 0], C[..., 0]
    safe = jnp.where(Mc > 0., Mc, 1.)
    vc, zc = C[..., 1]/safe, C[..., 3]/safe
    slip = vh-vc
    variable = geom["temperature"] is not None
    T = jnp.where(Mc > 0., geom["temperature"], model.temperature) if variable else model.temperature
    skin = geom.get("skin")
    thermal = None
    if skin is not None:
        _, T = cloud_skin.temperatures(C, skin, model.temperature)

        def thermal(g, l):
            return cloud_skin.thermal(skin, C, g, l)

    geom = dict(geom)
    emit = geom.pop("emit", None)
    stir = geom.pop("stir", None)
    selective = geom.pop("selective", None)
    erode = geom.pop("erode", None)
    react = geom.pop("react", None)
    cell = geom.pop("cell_volume", None)
    K = geom.get("cloud_K")
    original = geom.get("retained_mass")
    volume_credit = geom.pop("volume_credit", None)
    credit = None
    if volume_credit is not None:
        carried = volume_credit if K is None else volume_credit+GAMMA*K

        def credit(g, l):
            return cloud_internal.shed(carried, Mc, g, l, skin)
    elif K is not None:
        def credit(g, l):
            return GAMMA*cloud_internal.shed(K, Mc, g, l, skin)

    hc = CP*T
    stream = replace(model, population="fixed") if model.sectional else model

    def rates(q, C, t, M, eddies):
        # Cloud separations use the whole cell. Gas pressure and density
        # use only the volume open to the diffuse phase.
        geometry = geom if cell is None else dict(geom, volume=cell)
        s = local(q, C, stream, cooling, time=t, hot_mass=M, **geometry,
                  confining=_pressure(q, geom["volume"], eddies, confinement),
                  fields=_fields(fields, M, eddies, wake))
        return s, *_coupled(s, stream, cooling)

    # Predict the pressure, velocities and masses used by the midpoint rates.
    s, r, counts = rates(q, C, time, Mh, KL)
    freq = frequency(q, Mh, C, r, hc, counts, skin)
    g, l, d = (.5*dt*value for value in r[:3])
    partial0 = .5*dt*r.partial
    predicted = g, l, d
    # In table-driven pure growth the mixed gas can reach the cooling
    # cutoff before the ambient gas reaches thermal equality.
    pure_table = (cooling is not None and fields is None and not (model.f_mix or model.c_drag)
                  and not isinstance(r, RadiatingRates)
                  and (model.law == "fb22" or type(model.law) in
                       (Dutta25, FB22Net, MixingParcel, TurbulentInterface)))
    growth = callable(model.law) or (cooling is not None and model.f_cool > 0. and model.f_turb > 0.)
    equilibrate = cell is None and (pure_table or isinstance(r, RadiatingRates)
                   or fields is not None or wake is not None or
                   growth and (variable or cooling is None or T >= cooling.cutoff*(1.-TEMPERATURE_RTOL)))
    used = f = jnp.ones_like(Mh)
    if equilibrate:
        # Of the cooling bins, the one with the highest threshold stops first.
        Tc = jnp.maximum(T, cooling.cutoff**2/T) if pure_table else T
        if variable and C.ndim == 3:
            active = (g > 0.) | (partial0 > 0.)
            if skin is not None:
                active |= (l > 0.)
            Tc = jnp.max(jnp.where(active, Tc, 0.), axis=0)
            Tc = jnp.where(Tc > 0., Tc, jnp.min(T, axis=0))
        incoming = hc if variable else None
        # Predict halfway to the estimated time of reaching Tc, so the
        # temperature switch cannot erase both transfers at the midpoint.
        excess = Mh*(p/rho-Tc)/(GAMMA-1)
        available = jnp.maximum(excess-4*TEMPERATURE_RTOL*Mh*Tc/(GAMMA-1), 0.)
        full = 2*_thermal_cost(Tc, CP*p/rho, slip, g, l, d, incoming, wake, partial0)
        if credit is not None:
            full -= _sum_classes(credit(2*g, 2*l))
        f = jnp.where(full > available, available/jnp.where(full > 0., full, 1.), 1.)
        if skin is not None:
            _, _, _, limit = _mixed_stop(excess, Tc, CP*p/rho, Mh, safe, vh, vc,
                                         2*g, 2*l, 2*d, hc, wake, 2*partial0, thermal, credit)
            f = jnp.minimum(f, limit)
        g, l, d = f*g, f*l, f*d
    hm, cm = Mh+_sum_classes(l)-_sum_classes(g), Mc+g-l
    vm = vc+(g*slip+d)/safe
    km, withdrawn, stored = _eddies(KL, wake, Mh, g, l, d, slip, r.radius)
    shed = hc
    if skin is not None:
        dh, cmatter, shed = cloud_skin.exchange(skin, U, C, g, l)
    heat = l*(shed+.5*slip**2) - g*CP*p/rho + d*slip - stored - f*partial0
    if K is not None:
        remaining = cloud_internal.retained(K, Mc, g, l, skin)
        heat += GAMMA*(K-remaining).sum(-1)
        geom["cloud_K"] = remaining
    if volume_credit is not None:
        heat += cloud_internal.shed(volume_credit, Mc, g, l, skin)
    qm = jnp.column_stack((rho*(hm/Mh), vh-_sum_classes(l*slip+d)/Mh,
                           p+(GAMMA-1)*_sum_classes(heat)/geom["volume"], zh-_sum_classes(l*(zh-zc))/Mh))
    if cell is not None:
        # Evaluate the same midpoint law at the changed common pressure
        # and diffuse volume. A comoving withdrawal at matched enthalpy
        # leaves the thermodynamic states unchanged.
        change = shed*(g-l)
        if K is not None:
            change += GAMMA*(remaining-K).sum(-1)
        volume, initial = geom["volume"], p
        if KL is not None:
            initial += (GAMMA-1.)*cascade.energy(KL)/volume
            heat += stored-GAMMA*withdrawn
        if volume_credit is None:
            pressure = initial+(GAMMA-1.)*_sum_classes(heat+change)/cell
            z = (pressure/initial)**(1./CP)
            H = z*(CP*initial*(cell-volume)+_sum_classes(change))
            geom["volume"] = cell-H/(CP*pressure)
        else:
            # Capture creates volume at ambient pressure. Stripping
            # returns the actual donor volume, including any imbalance.
            paid = cloud_internal.retained(volume_credit, Mc, g, l, skin)-volume_credit
            dV = (change/CP+paid.sum(-1))/initial
            bulk, face = geom["cloud_density"]
            new_volume = Mc/jnp.where(bulk>0., bulk, 1.)+dV
            bulk = cm/jnp.where(new_volume>0., new_volume, 1.)
            face_new = bulk
            if skin is not None:
                layer = cloud_skin.records(cmatter-C[..., 5:], skin)[..., -1]
                if K is not None:
                    layer += GAMMA*(remaining-K)
                move = (layer[..., -1]/CP+paid[..., -1])/initial
                outside = Mc*skin[-1]/jnp.where(face>0., face, 1.)+move
                face_new = cm*skin[-1]/jnp.where(outside>0., outside, 1.)
            geom["cloud_density"] = (bulk, face_new)
            geom["volume"] = volume-_sum_classes(dV)
            pressure = (volume*initial+(GAMMA-1.)*_sum_classes(heat+initial*dV))/geom["volume"]
            z = jnp.ones_like(pressure)
        if KL is not None:
            keep = 1.-_sum_classes(g)/(Mh+.5*_sum_classes(l))
            km = cascade.adiabatic(km, volume*keep/geom["volume"])
            pressure -= (GAMMA-1.)*cascade.energy(km)/geom["volume"]
        geom["temperature"] = T*z
        if skin is not None:
            # The skin law reads its temperature from the transported
            # layer records. Scale only their thermal enthalpies.
            layer = cloud_skin.records(cmatter, skin).at[..., -1].multiply(z[:, None])
            cmatter = layer.reshape(cmatter.shape)
        if K is not None:
            geom["cloud_K"] = remaining*z[:, None]
        qm = qm.at[:, 0].set(hm/geom["volume"]).at[:, 2].set(pressure)
    Cm = C.at[..., 0].set(cm).at[..., 1].set(cm*vm)
    Cm = Cm.at[..., 3].set(cm*(zc+g*(zh-zc)/safe))
    if skin is not None:
        qm = jnp.column_stack((qm, (U[:, 4:]+dh.sum(0))/hm[:, None]))
        Cm = Cm.at[..., 5:].set(cmatter)
    elif U.shape[-1] > 4:
        h, c = q[:, 4:], C[..., 5:]/safe[..., None]
        dh = l[..., None]*(c-h)
        qm = jnp.column_stack((qm, h+(dh.sum(0) if C.ndim == 3 else dh)/Mh[:, None]))
        Cm = Cm.at[..., 5:].set(cm[..., None]*(c+(g/safe)[..., None]*(h-c)))
    Cm, _, _ = change_number(Cm, .5*dt, counts, stream)
    geom["surface"] = _surface(model, s.shape-1., s, Cm, .5*dt*f, g, l)
    if original is not None:
        geom["retained_mass"] = _retained_mass(original, Mc, g, l, cm)
    mid, r, counts = rates(qm, Cm, time+.5*dt, hm, km)
    midheat = hc if skin is None and cell is None else CP*mid.temperature
    peak = dt*jnp.maximum(freq, frequency(qm, hm, Cm, r, midheat, counts, skin))
    if cell is not None:
        # A failed prediction must trigger a retry. A negative thermal
        # pressure would otherwise simply switch off the local rates.
        valid = (geom["volume"] > 0.) & (hm > 0.) & (qm[:, 2] > 0.)
        peak = jnp.where(jnp.all(valid) & jnp.all(cm >= 0.), peak, jnp.inf)
    G, L, D = (dt*value for value in r[:3])
    partial = dt*r.partial
    hh = CP*qm[:, 2]/qm[:, 0]
    if equilibrate:
        # FB22 with stripping or drag cannot have pure growth.
        if callable(model.law) or fields is not None or wake is not None or not (model.f_mix or model.c_drag):
            G, hh, used = _condensation(Mh, p/rho, Tc, hh, slip, predicted, (G, L, D), partial0+partial)
            if variable:
                L, D = L*used, D*used
        G, L, D, portion = _mixed_stop(excess, Tc, hh, Mh, safe, vh, vc, G, L, D,
                                       incoming, wake, partial, thermal, credit)
        partial *= portion
        used *= portion
    dm = G-L

    dp, dw, hstar, cstar = _donors(Mh, safe, G, L, D, vh, vc, zh, zc)
    if skin is not None:
        # Both growth and stripping carry the step-mean skin enthalpy.
        dh, cmatter, hc, hot_donor, cold_donor = cloud_skin.exchange(skin, U, C, G, L, donors=True)
        if erode is not None or react is not None:
            donors = cloud_skin.retained_donors(skin, C, G, L, hot_donor)
        C = C.at[..., 5:].set(cmatter)
    de = cstar*dp + (hc+phi-.5*cstar**2)*dm
    KL, dropout, stored = _eddies(KL, wake, Mh, G, L, D, hstar-cstar, r.radius)
    target = hc if cell is None else midheat
    loss = dropout if cell is None or km is None else GAMMA*G*cascade.energy(km)/hm
    cost = hh - target + .5*(hstar-cstar)**2
    radiation = G*cost+loss+partial
    delta = jnp.stack((dm, dp, de, dw), axis=-1)
    C = C.at[..., :4].add(delta)
    C, added, removed = change_number(C, dt, counts, stream)
    hot = (-delta).at[..., 2].add(-radiation)
    if skin is not None:
        hot = jnp.concatenate((hot, dh), axis=-1)
        peak = jnp.where(jnp.any((G > 0.) & (hh < target)), jnp.inf, peak)
    elif U.shape[-1] > 4:
        transfer = jax.vmap(_transfer(Mh, safe, G, L), in_axes=(-1, -1, None), out_axes=-1)
        change, hot_donor, cold_donor = transfer(h, c, 0.)
        C = C.at[..., 5:].add(change)
        hot = jnp.concatenate((hot, -change), axis=-1)

    passage = None
    if selective is not None or (skin is None and (erode is not None or react is not None)):
        # Some of the incoming hot material can be stripped during the
        # same step. Recover the two positive contributions in _transfer.
        mass = C[..., 0]
        ac = mass+jnp.sqrt(safe)*jnp.sqrt(jnp.maximum(mass, 0.))
        received = G*(ac/jnp.where(ac+L > 0., ac+L, 1.))
        donors = received, mass-received, hot_donor, c, 0.
    if erode is not None and selective is None and react is None:
        received, remaining, incoming, resident, core = donors
        new, passage, fraction = erode(mid, received, remaining, cost, incoming, resident,
                                       C[..., 5:], duration=dt*used, hot_mass=hm,
                                       slip=hstar-cstar, protected=core)
        C = C.at[..., 5:].set(new)
        peak = jnp.maximum(peak, jnp.max(fraction))

    # Return the remnant and its tracer, momentum and energy before removing N.
    mass = model.mass.masses[0] if model.sectional else _launch_mass(model)
    destroyed = (C[..., 4] > 0.) & (C[..., 0] <= model.destroy_fraction*mass*C[..., 4])
    # Far down an upwind tail, floating-point underflow can erase the count
    # first. Return any residual cloud mass too small to change the gas mass.
    tiny = .25*jnp.finfo(Mh.dtype).eps*Mh
    destroyed |= (C[..., 4] == 0.) & (C[..., 0] >= 0.) & (C[..., 0] < tiny)
    remnant = jnp.where(destroyed[..., None], C, 0.)
    zero = jnp.zeros_like(Mh)
    surface = _surface(model, s.shape-1., mid, C-remnant, dt*used, G, L)
    ledger = Ledger(hot, G, L, D, radiation, r.radius, hstar, cstar, remnant,
                    _sum_classes(added), _sum_classes(removed), zero, zero, dropout, stored, KL, surface, partial,
                    passage=passage)
    if cell is not None and km is not None:
        ledger = ledger._replace(eddy_enthalpy=loss)
    if original is not None:
        if selective is None:
            kept = _retained_mass(original, Mc, G, L, (C-remnant)[..., 0])
            ledger = ledger._replace(retained_mass=kept)
        peak = jnp.where(jnp.all(jnp.isfinite(s.retained)), peak, jnp.inf)
    cold = C-remnant
    if selective is not None:
        _, donor, _ = _transfer(Mh, safe, G, L)(zh, zc, 0.)
        old = jnp.concatenate((zc[..., None], c[..., :-1]), axis=-1)
        material = jnp.column_stack((donor, hot_donor[:, :-1]))
        cold = cold.at[..., -1].set(cold[..., 0]*hc)

        def process(incoming, resident, records, spread):
            paid = cost-spread/jnp.where(G>0., G, 1.)
            return erode(mid, incoming, resident, paid, hot_donor, c, records,
                         duration=dt*used, hot_mass=hm, slip=hstar-cstar, protected=0.)

        cold, ledger, fraction = selective(mid, model, received, cold, old, material, s.retained,
                                           ledger, process=None if erode is None else process)
        peak = jnp.maximum(peak, jnp.max(fraction))
        remnant = ledger.remnant

    returned = remnant[..., 5:]
    if skin is not None:
        returned = cloud_skin.diffuse(cloud_skin.records(returned, skin).sum(-2), skin)
    hot += jnp.concatenate((remnant[..., :4], returned), axis=-1)
    if C.ndim == 3:
        hot = hot.sum(0)
    work = retained = None
    if K is not None:
        retained = cloud_internal.retained(K, Mc, G, L, skin)
        retained = jnp.where(destroyed[..., None], 0., retained)
        hot = hot.at[:, 2].add(GAMMA*(K-retained).sum((0, 2)))
        slip = hstar-cstar
        work = jnp.stack((D*slip, D*slip+.5*L*slip**2-stored), -1)
    if volume_credit is not None:
        kept = cloud_internal.retained(volume_credit, Mc, G, L, skin)
        kept = jnp.where(destroyed[..., None], 0., kept)
        hot = hot.at[:, 2].add((volume_credit-kept).sum((0, 2)))
        volume_credit = kept
    ledger = ledger._replace(hot=hot, work=work, cloud_K=retained, volume_credit=volume_credit)
    if track is not None:
        shed = L[..., None]*track(cold_donor) + track(returned)
        captured = G[..., None]*track(hot_donor)
        axes = tuple(range(G.ndim))
        ledger = ledger._replace(received=jnp.stack((shed.sum(axes), captured.sum(axes))))
    if stir is not None:
        amount = stir(mid, ledger)
        if isinstance(amount, tuple):
            gain, heat, carried = amount
            carried = cloud_internal.carried(carried, Mc, G, L, skin)
            carried = jnp.where(destroyed[..., None], 0., carried)
            ledger = ledger._replace(cloud_K=ledger.cloud_K+carried/GAMMA,
                                     radiation=ledger.radiation-carried.sum(-1))
        else:
            gain, heat = amount, jnp.zeros_like(amount)
            carried = jnp.zeros_like(K) if K is not None else None
        ledger = ledger._replace(stirring=gain, surface_heat=heat, carried=carried)
    if react is not None:
        cold, ledger, fraction = react(mid, ledger, cold, donors, dt*used, hm)
        peak = jnp.maximum(peak, fraction)
    elif emit is not None:
        ledger = ledger._replace(photons=emit(mid, ledger))
    return U+hot, cold, ledger, jnp.max(peak), used


def _exchange(U, C, q, dt, phi, model, cooling, time, geom, fields, KL, wake,
              confinement, track=None):
    if geom["temperature"] is None or C.ndim < 3 or len(C) == 1 or "cell_volume" in geom:
        return _exchange_once(U, C, q, dt, phi, model, cooling, time, geom,
                              fields, KL, wake, confinement, track)[:4]

    # Consume the remainder of the step after each temperature switch.
    # A trace warm population must never stop condensation onto colder bins.
    zero = jnp.zeros_like(U[:, 0])
    z = jnp.zeros_like(C[..., 0])
    empty = Ledger(jnp.zeros_like(U), z, z, z, z, z, zero, z, jnp.zeros_like(C),
                   zero, zero, zero, zero, z, z, KL, geom["surface"], z)
    if geom.get("cloud_K") is not None:
        empty = empty._replace(work=jnp.stack((z, z), -1), cloud_K=geom["cloud_K"])
    empty = empty._replace(volume_credit=geom.get("volume_credit"), retained_mass=geom.get("retained_mass"))
    if track is not None:
        empty = empty._replace(received=jnp.zeros((2, track(U[0, 4:]).size)))
    if geom.get("erode") is not None:
        empty = empty._replace(passage=jnp.zeros((2, *empty.received.shape)))
    if geom.get("stir") is not None:
        carried = None if empty.cloud_K is None else jnp.zeros_like(empty.cloud_K)
        empty = empty._replace(stirring=z, surface_heat=z, carried=carried)
    if geom.get("selective") is not None:
        empty = empty._replace(capture_spread=z, capture_unsampled=z)
    if geom.get("react") is not None:
        empty = empty._replace(capture_unsampled=z)
    if geom.get("emit") is not None:
        empty = empty._replace(photons=geom["emit"](None, empty))

    def advance(state):
        i, elapsed, u, c, total, peak = state
        q = _gas(u, geom["volume"], phi, total.KL)
        T = geom["temperature"] if geom.get("selective") is None else cloud_temperature(c, phi, model)
        u, c, b, change, used = _exchange_once(
            u, c, q, dt*(1.-elapsed), phi, model, cooling, time+dt*elapsed,
            dict(geom, temperature=T, cloud_K=total.cloud_K, volume_credit=total.volume_credit,
                 surface=total.surface, retained_mass=total.retained_mass),
            fields, total.KL, wake, confinement, track)
        span = (1.-elapsed)*used
        b = b._replace(radius=span*b.radius, hstar=span*b.hstar, cstar=span*b.cstar)
        total = jax.tree.map(jnp.add, total, b)._replace(
            KL=b.KL, surface=b.surface, cloud_K=b.cloud_K, volume_credit=b.volume_credit,
            retained_mass=b.retained_mass)
        return i+1, elapsed+span, u, c, total, jnp.maximum(peak, change)

    def unfinished(state):
        # A cooler cohort can enter and reactivate a bin that just
        # reached thermal balance. Allow repeated switches before retry.
        limit = len(C)+1 if geom.get("selective") is None else max(len(C)+1, 32)
        return (state[0] < limit) & jnp.any(state[1] < 1.)

    init = (0, zero, U, C, empty, zero[0])
    _, elapsed, gas, cold, ledger, peak = jax.lax.while_loop(unfinished, advance, init)
    return gas, cold, ledger, jnp.where(jnp.all(elapsed >= 1.-1.e-12), peak, jnp.inf)


def frequency_cells(U, C, volume, phi, model, cooling=None, *, position=None, time=0.,
                    temperature=None, fields=None, KL=None, wake=None, confinement=False, surface=None,
                    skin=None, retained_mass=None):
    """Inverse timestep [s⁻¹]. Resolve gross transfer, slip damping and parent depletion."""
    q = _gas(U, volume, phi, KL)
    r, counts = coupled_rates(q, C, model, cooling, time=time, volume=volume, position=position,
                              confining=_pressure(q, volume, KL, confinement),
                              temperature=temperature, surface=surface, skin=skin, retained_mass=retained_mass,
                              fields=_fields(fields, U[:, 0], KL, wake))
    T = model.temperature if temperature is None else jnp.where(C[..., 0] > 0., temperature, model.temperature)
    if skin is not None:
        _, T = cloud_skin.temperatures(C, skin, model.temperature)
    return frequency(q, U[:, 0], C, r, CP*T, counts, skin)


def exchange_cells(U, C, volume, phi, dt, model, cooling=None, *, position=None, time=0.,
                   temperature=None, fields=None, KL=None, wake=None, confinement=False, surface=None,
                   skin=None, track=None, cloud_K=None, cloud_density=None, volume_credit=None,
                   cell_volume=None, retained_mass=None, emit=None, stir=None, binary=True,
                   erode=None, selective=None, react=None):
    """Advance local hot–cold transfer and optional binary splits and mergers.

    U[:, :4] holds gas mass, momentum, total energy including potential, and
    wind mass. C[..., :5] holds the cloud counterparts incl. enthalpy, then
    number. Append matching extensive passive inventories to both arrays.
    KL stores turbulent energy (included in U) and its length moment.
    Four columns keep separate stellar and wake pairs, in that order.

    The default cold enthalpy per mass is CP*model.temperature. Supply
    temperature = cloud_temperature(C, phi, model) for variable enthalpy.
    fields(local) may override inverse cooling/mixing times and rms speed.
    confinement=True includes isotropic eddy pressure in cloud geometry.
    With stretching, initialize surface with sphere_measure and evolve ledger.surface.
    For a law with retained_mass=True, initialize retained_mass with C[..., 0]
    and carry ledger.retained_mass to the next step. Binary events distribute
    this inventory with the mass of each parent.
    Supply cloud_K[stream, shell, layer] separately from the thermal cloud
    state to include its pressure and return stripped enthalpy to the gas.
    Total energy additionally includes GAMMA*ledger.cloud_K.sum().
    With independent layer volumes supply cloud_density=(bulk, face)
    and the signed layer energy volume_credit=(P_external-P_cloud)*V.
    Density is frozen through this exchange step. Condensation enters in
    balance, and the ledger retains the credit of surviving material.
    Optional skin gives a fixed tuple of layer mass fractions. Each
    cloud record ends in thermal enthalpy. See docs/cloud-skin.md.
    When cell_volume is supplied, volume gives the diffuse volume and
    the rate law receives the full cell_volume in Local.volume.
    The gas energy increment applies to E_hot − P V_cloud. The caller
    must apply the reversible pressure work. See docs/displacement.md.
    An optional linear track(record) selects passive quantities for
    ledger.received[hot or cold, quantity]. It must accept flat records
    from one or all layers. Remnants count as transfer into hot gas.
    emit(midpoint, ledger) assigns photons to the actual integrated
    losses at each substep. emit(None, empty_ledger) initializes counts.
    stir(midpoint, ledger) marks a portion of radiation the caller may
    redirect into a surviving cloud's internal energy. emit sees this mark.
    Return stirring alone or (stirring, heat, advected random enthalpy).
    Distribute the third argument like the mass over the cloud layers.
    erode(midpoint, supplied, remaining, cost, hot, cold, after, **limits) can
    process grains in the two contributions to the final cold inventory.
    Limits supply duration, diffuse mass, slip and any protected interior.
    Cost is the energy removed per captured hot mass. The callback
    returns the passive record, grain budgets and mass fraction cycled.
    react(midpoint, ledger, cold, donors, duration, hot_mass) instead
    updates the surviving ions, erosion, radiation and photons together.
    It returns the new cold record, ledger and peak cycled fraction.
    With selective capture, supplied, remaining and after each have a
    leading cohort axis. Cost excludes kinetic energy kept by the cohorts.
    Donor entries refer to the streams present during exchange, which
    can change bins or merge during the last population half step.
    Set binary=False to settle donor sources before advancing sectional
    events separately. The smallest pivot still sets the remnant floor.
    A SelectiveCapture model sorts uniform radiating clouds after each
    transfer. The final passive column must be the cloud enthalpy record.

    Return gas, cold, Ledger and peak fractional change. Reject if peak
    exceeds model.step_fraction or the new states are unphysical.
    """
    if U.shape[-1] != C.shape[-1]-1:
        raise ValueError("Supply matching hot and cold passive columns")
    if track is not None and U.shape[-1] == 4:
        raise ValueError("Tracking material requires passive columns")
    if model.stretching != (surface is not None):
        raise ValueError("Supply a surface inventory only for a model with evolving area")
    if model.retained_mass != (retained_mass is not None):
        raise ValueError("Supply retained_mass only for a law tracking launch material")
    binary = binary and model.sectional
    if skin is not None:
        if (C.ndim != 3 or temperature is None or len(skin) < 2 or U.shape[-1] == 4
                or (U.shape[-1]-4) % len(skin)):
            raise ValueError("Surface exchange requires streams with layer records and variable temperature")
        if not all(w > 0. for w in skin) or abs(sum(skin)-1.) > 1.e-12:
            raise ValueError("Surface exchange requires positive layer fractions summing to one")
        if fields is None and cooling is not None:
            raise ValueError("Supply interface cooling fields for surface exchange")
    q = _gas(U, volume, phi, KL)
    geom = dict(volume=volume, position=position, temperature=temperature, skin=skin, surface=surface)
    if emit is not None:
        geom["emit"] = emit
    if stir is not None:
        geom["stir"] = stir
    if selective is not None:
        if (binary or not model.sectional or model.mass.velocity_edges is None or
                skin is not None or cloud_K is not None or volume_credit is not None or
                cell_volume is not None or temperature is None or stir is not None or U.shape[-1] < 5):
            raise ValueError("Selective capture needs uniform radiating velocity bins and binary=False")
        geom["selective"] = selective
    if erode is not None:
        if track is None or binary:
            raise ValueError("Grain passages need tracked streams and separate binary events")
        geom["erode"] = erode
    if react is not None:
        if selective is not None or binary or emit is None or U.shape[-1] < 5:
            raise ValueError("Reacting capture needs emitting streams with separate population events")
        geom["react"] = react
    if retained_mass is not None:
        R = jnp.asarray(retained_mass)
        if binary:
            # Pooling two streams must not hide an invalid donor inventory.
            R = jnp.where(jnp.isfinite(retained_fraction(C, R)), R, jnp.nan)
        geom["retained_mass"] = R.astype(jnp.result_type(C, R))
    if cell_volume is not None:
        if binary or temperature is None:
            raise ValueError("Displacement requires thermal streams and separate binary event steps")
        if KL is not None and not confinement:
            raise ValueError("Volume displacement requires total pressure confinement")
        geom["cell_volume"] = cell_volume
    if cloud_K is not None:
        if binary or C.ndim != 3 or temperature is None:
            raise ValueError("Cloud motions need independent streams and thermal enthalpies")
        cloud_K = jnp.asarray(cloud_K)
        if (cloud_K.ndim != 3 or cloud_K.shape[:2] != C.shape[:2] or
                cloud_K.shape[-1] < 1 or (skin is not None and cloud_K.shape[-1] != len(skin))):
            raise ValueError("cloud_K needs one energy per stream, shell and layer")
        geom["cloud_K"] = cloud_K
    if cloud_density is not None or volume_credit is not None:
        if (binary or temperature is None or C.ndim != 3 or cloud_density is None
                or len(cloud_density) != 2 or volume_credit is None):
            raise ValueError("Independent stream volumes need densities and layer pressure credits")
        volume_credit = jnp.asarray(volume_credit)
        if (volume_credit.ndim != 3 or volume_credit.shape[:2] != C.shape[:2]
                or not volume_credit.shape[-1] or (skin is not None and len(skin) != volume_credit.shape[-1])
                or (cloud_K is not None and cloud_K.shape != volume_credit.shape)):
            raise ValueError("Supply one signed pressure credit per stream, shell and layer")
        geom.update(cloud_density=cloud_density, volume_credit=volume_credit)
    if not binary:
        return _exchange(U, C, q, dt, phi, model, cooling, time, geom, fields,
                         KL, wake, confinement, track)

    def evolve(c, q, mass, eddies, start, inventories, sort):
        c = pack_moments(c, model, inventories)

        def states(row, elapsed):
            cloud, moments = split_moments(row, model)
            T = None if temperature is None else cloud_temperature(cloud, phi, model)
            return local(q, cloud, model, cooling, volume=volume, position=position,
                         confining=_pressure(q, volume, eddies, confinement), **moments,
                         time=start+elapsed, temperature=T, skin=skin, fields=_fields(fields, mass, eddies, wake))

        c, events, spent = kinetic.advance(c, .5*dt, model, cooling, states, sort=sort)
        c, moments = split_moments(c, model, projected=True)
        return c, moments, events, spent

    C, moments, before, left = evolve(C, q, U[:, 0], KL, time, geom,
                                      sort=model.mass.velocity_edges is not None)
    geom.update(moments)
    if temperature is not None:
        geom["temperature"] = cloud_temperature(C, phi, model)
    gas, C, ledger, peak = _exchange(U, C, q, dt, phi, model, cooling, time, geom,
                                     fields, KL, wake, confinement, track)
    q = _gas(gas, volume, phi, ledger.KL)
    C, moments, after, right = evolve(C, q, gas[:, 0], ledger.KL, time+.5*dt,
                                      ledger._asdict(), sort=True)
    events = jax.tree.map(lambda a, b: a+b, before, after)
    ledger = ledger._replace(**moments, **events._asdict())
    return gas, C, ledger, jnp.maximum(peak, 2.*jnp.maximum(left, right))
