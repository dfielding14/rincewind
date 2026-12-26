"""Coupled ALE evolution of a diffuse gas and pressure-confined cold clouds."""

from collections import namedtuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import cold_flow
from .advance import State, THERMAL_LIMIT, THERMAL_TARGET, split_step, valid, wave_limits
from .clouds import Clouds, Sizes, TEMPERATURE_RTOL, coupled_rates
from .physics import GAMMA, potential
from .radial import centers, primitives, volumes

CP = GAMMA/(GAMMA-1)
Transfer = namedtuple("Transfer", "hot_exchange cloud_grown cloud_shed drag_impulse mix_radiated "
                                  "cloud_dissolved cloud_destroyed cloud_fragmented cloud_coagulated")
CoupledState = namedtuple("CoupledState", State._fields + (
    "C", "cold_outward", "cold_force", "cold_injected", "cold_merged", "cold_gravity_error",
    "transfer", "exchange_peak"))


def _sum_classes(y):
    """Sum a scalar shell field over its optional leading class axis."""
    return y.sum(0) if y.ndim == 2 else y


def _launch_mass(model):
    if isinstance(model.mass, Sizes):
        return jnp.asarray(model.mass.masses)[:, None]
    return model.mass


def population(M, v, x, gravity, model):
    """Divide the shell mass M among launch classes. Initially no wind tracer."""
    if isinstance(model.mass, Sizes):
        M = jnp.asarray(model.mass.weights)[:, None]*M
    energy = CP*model.temperature + .5*v**2 + potential(centers(x), *gravity)
    return jnp.stack((M, M*v, M*energy, jnp.zeros_like(M), M/_launch_mass(model)), axis=-1)


def source(x, gravity, rsrc, model):
    """Volume-weighted loading in an annulus, including partly covered shells."""
    if not model.mdot:
        return population(jnp.zeros(len(x)-1), 0., x, gravity, model)

    def fraction(inner, outer):
        overlap = volumes(jnp.clip(x, rsrc*inner, rsrc*outer))
        return overlap/overlap.sum()

    if isinstance(model.mass, Sizes) and model.mass.annuli is not None:
        share = jax.vmap(fraction)(*jnp.asarray(model.mass.annuli).T)
    else:
        share = fraction(model.launch_inner, model.launch_outer)
    # population applies the class mass fractions to these spatial weights.
    return population(model.mdot*share, model.velocity, x, gravity, model)


def initial(state, gravity, model, cold_profile):
    x = state.x
    C = population(jnp.zeros(len(x)-1), 0., x, gravity, model)
    if cold_profile is not None:
        cold = np.asarray(cold_profile(np.asarray(centers(x))), float)
        if cold.shape != (len(x)-1, 2) or not np.isfinite(cold).all() or np.any(cold[:, 0] < 0):
            raise ValueError("cold_profile(r) must give finite (density >= 0, velocity) per shell")
        C = population(cold[:, 0]*volumes(x), cold[:, 1], x, gravity, model)
    return CoupledState(*state, C, jnp.zeros(5), 0., jnp.zeros(5), 0., 0.,
                        Transfer(jnp.zeros(4), 0., 0., 0., 0., 0., 0., 0., 0.), 0.)


def frequency(q, Mh, C, r, hc, counts=None):
    """Bound gross changes in mass and number, slip damping and hot heating."""
    slip = q[:, 1] - cold_flow.velocity(C)
    Mc = jnp.where(C[..., 0] > 0., C[..., 0], 1.)
    inertia = r.grow+r.loss + abs(r.drag)/jnp.where(slip != 0., abs(slip), 1.)
    e = q[:, 2]/((GAMMA-1)*q[:, 0])
    heat = r.loss*(hc + .5*slip**2) + r.drag*slip
    freq = jnp.maximum(_sum_classes(inertia)/Mh + inertia/Mc, _sum_classes(GAMMA*r.grow+heat/e)/Mh)
    if counts is not None:
        number = (counts.fragment+counts.coagulate)/jnp.where(C[..., 4] > 0., C[..., 4], 1.)
        freq = jnp.maximum(freq, jnp.maximum(number, counts.frequency))
    return freq.max()


def change_number(C, dt, counts, model):
    """Apply the gross changes to N with the already updated cold mass."""
    add, remove = dt*counts.fragment, dt*counts.coagulate
    if hasattr(model.population, "limit_fragment"):
        # Mergers in the same update make room for breakup at the mass cutoff.
        remaining = jnp.maximum(C[:, 4] - remove, 0.)
        limited = model.population.limit_fragment(add, C[:, 0], remaining, model)
        add = jnp.where((0. <= limited) & (limited <= add), limited, jnp.nan)
    return C.at[..., 4].add(add-remove), add, remove


def _condensation(Mh, Th, Tc, hh, slip, predicted, transfer):
    """Limit pure growth and integrate hot donor enthalpy (docs/cloud-events.md)."""
    g, l, d = predicted  # Initial rates times dt/2
    G, L, D = transfer   # Midpoint rates times dt
    # Recovering comoving velocities can introduce roundoff in stripping and
    # drag. Require negligible heating at both stages and keep all fluxes.
    heat = (2*l+L)*(Tc + slip**2) + (2*abs(d)+abs(D))*abs(slip)
    pure = _sum_classes(heat) <= TEMPERATURE_RTOL * _sum_classes(2*g+G)*Tc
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
    # Mean donor enthalpy = Th/(gamma-1) * (1-s^5)/(1-s^3).
    # Cancel 1-s analytically so zero (or tiny) G needs no special case.
    remain = 1.-_sum_classes(G)/Mh
    s = jnp.cbrt(remain)
    mean = Th/(GAMMA-1) * (1. + remain*(1.+s)/(1.+s+s*s))
    return G, jnp.where(pure, jnp.maximum(mean, CP*Tc), hh)


def _thermal_cost(Tc, hh, slip, G, L, D):
    """Decrease in hot thermal energy above the cloud temperature."""
    return _sum_classes(G*(hh-Tc/(GAMMA-1)) - L*(Tc+.5*slip**2) - D*slip)


def _mixed_stop(excess, Tc, hh, Mh, Mc, vh, vc, G, L, D):
    """Find the fraction of mixed exchange that leaves the gas at Tc."""
    def cost(f):
        _, _, hot, cold = _donors(Mh, Mc, f*G, f*L, f*D, vh, vc, 0., 0.)
        return f*_thermal_cost(Tc, hh, hot-cold, G, L, D)

    stop = (excess > 0.) & (cost(1.) > excess+64*jnp.finfo(Mh.dtype).eps*Mh*Tc)

    def limit():
        # A fraction 2^-36 of a substep is below the temperature tolerance.
        def bisect(i, f):
            trial = f + 2.**(-1-i)
            return jnp.where(cost(trial) > excess, f, trial)

        f = jax.lax.fori_loop(0, 36, bisect, jnp.zeros_like(Mh))
        f = jnp.where(stop, f, 1.)
        return f*G, f*L, f*D

    return jax.lax.cond(stop.any(), limit, lambda: (G, L, D))


def _donors(Mh, Mc, G, L, D, vh, vc, zh, zc):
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

    dp, hstar, cstar = transfer(vh, vc, D)
    dw, _, _ = transfer(zh, zc, 0.)
    return dp, dw, hstar, cstar


def exchange(U, C, x, dt, gravity, model, cooling, *, time=0.):
    """Midpoint exchange at fixed shell volume and potential.

    The caller rejects trials whose returned fractional change exceeds
    model.step_fraction. Donors exchange enthalpy and momentum in both
    directions even at zero net mass transfer.
    """
    q = primitives(U, x, gravity)
    rho, vh, p, zh = q.T
    Mh, Mc = U[:, 0], C[..., 0]
    safe = jnp.where(Mc > 0., Mc, 1.)
    vc, zc = C[..., 1]/safe, C[..., 3]/safe
    slip = vh-vc
    hc = CP*model.temperature
    geom = dict(volume=volumes(x), position=centers(x))
    phi = potential(geom["position"], *gravity)

    # Predict the pressure, velocities and masses used by the midpoint rates.
    r, counts = coupled_rates(q, C, model, cooling, time=time, **geom)
    freq = frequency(q, Mh, C, r, hc, counts)
    g, l, d = (.5*dt*value for value in r[:3])
    Tc = model.temperature
    predicted = g, l, d
    # A higher cooling cutoff can switch off growth before reaching Tc.
    growth = callable(model.law) or (cooling is not None and model.f_cool > 0. and model.f_turb > 0.)
    equilibrate = growth and (cooling is None or Tc >= cooling.cutoff*(1.-TEMPERATURE_RTOL))
    if equilibrate:
        # Predict halfway to the estimated time of reaching Tc, so the
        # temperature switch cannot erase both transfers at the midpoint.
        excess = Mh*(p/rho-Tc)/(GAMMA-1)
        available = jnp.maximum(excess-4*TEMPERATURE_RTOL*Mh*Tc/(GAMMA-1), 0.)
        full = 2*_thermal_cost(Tc, CP*p/rho, slip, g, l, d)
        f = jnp.where(full > available, available/jnp.where(full > 0., full, 1.), 1.)
        g, l, d = f*g, f*l, f*d
    hm, cm = Mh+_sum_classes(l)-_sum_classes(g), Mc+g-l
    vm = vc+(g*slip+d)/safe
    heat = l*(hc+.5*slip**2) - g*CP*p/rho + d*slip
    qm = jnp.column_stack((rho*(hm/Mh), vh-_sum_classes(l*slip+d)/Mh,
                           p+(GAMMA-1)*_sum_classes(heat)/geom["volume"], zh-_sum_classes(l*(zh-zc))/Mh))
    Cm = C.at[..., 0].set(cm).at[..., 1].set(cm*vm)
    Cm = Cm.at[..., 3].set(cm*(zc+g*(zh-zc)/safe))
    Cm, _, _ = change_number(Cm, .5*dt, counts, model)
    r, counts = coupled_rates(qm, Cm, model, cooling, time=time+.5*dt, **geom)
    peak = dt*jnp.maximum(freq, frequency(qm, hm, Cm, r, hc, counts))
    G, L, D = (dt*value for value in r[:3])
    hh = CP*qm[:, 2]/qm[:, 0]
    if equilibrate:
        # FB22 with stripping or drag cannot have pure growth.
        if callable(model.law) or not (model.f_mix or model.c_drag):
            G, hh = _condensation(Mh, p/rho, Tc, hh, slip, predicted, (G, L, D))
        G, L, D = _mixed_stop(excess, Tc, hh, Mh, safe, vh, vc, G, L, D)
    dm = G-L

    dp, dw, hstar, cstar = _donors(Mh, safe, G, L, D, vh, vc, zh, zc)
    de = cstar*dp + (hc+phi-.5*cstar**2)*dm
    radiation = G*(hh - hc + .5*(hstar-cstar)**2)
    delta = jnp.stack((dm, dp, de, dw), axis=-1)
    C = C.at[..., :4].add(delta)
    C, added, removed = change_number(C, dt, counts, model)
    hot = (-delta).at[..., 2].add(-radiation)

    # Return the remnant and its tracer, momentum and energy before removing N.
    destroyed = (C[..., 4] > 0.) & (C[..., 0] <= model.destroy_fraction*_launch_mass(model)*C[..., 4])
    # Far down an upwind tail, floating-point underflow can erase the count
    # first. Return any residual cloud mass too small to change the gas mass.
    tiny = .25*jnp.finfo(Mh.dtype).eps*Mh
    destroyed |= (C[..., 4] == 0.) & (C[..., 0] >= 0.) & (C[..., 0] < tiny)
    remnant = jnp.where(destroyed[..., None], C, 0.)
    hot += remnant[..., :4]
    if C.ndim == 3:
        hot = hot.sum(0)
    tallies = Transfer(hot.sum(0), G.sum(), L.sum(), D.sum(), radiation.sum(),
                       remnant[..., 0].sum(), remnant[..., 4].sum(), added.sum(), removed.sum())
    return U+hot, C-remnant, tallies, peak


def timestepper(motion, src, vmax, gravity, reservoir, cooling, transport, cfl,
                rsrc, model, thermal_limit):
    """Strang split the coupled update on one adaptive clock with full rollback."""
    hc = CP*model.temperature
    target = THERMAL_TARGET * thermal_limit/THERMAL_LIMIT

    def step(s, stop, rows, used):
        q = primitives(s.U, s.x, gravity)
        w, horizon, move = motion(s.t, s.x, q)
        limits = jnp.minimum(wave_limits(q, s.x, w, cfl), s.caps)
        if vmax:
            limits = limits.at[0].min(cfl*(s.x[1]-s.x[0])/vmax)
        if model.mdot:
            launch = (s.x[1:] > model.launch_inner*rsrc) & (s.x[:-1] < model.launch_outer*rsrc)
            speed = jnp.maximum(abs(w[1:]-model.velocity), abs(w[:-1]-model.velocity))
            limits = jnp.minimum(limits, jnp.where(launch, cfl*jnp.diff(s.x)/speed, jnp.inf))
        cold_dt = cold_flow.wave_limit(s.C, s.x, w, gravity, cfl, 0.)
        r, counts = coupled_rates(q, s.C, model, cooling, volume=volumes(s.x),
                                  position=centers(s.x), time=s.t)
        freq = frequency(q, s.U[:, 0], s.C, r, hc, counts)
        short = jnp.minimum(jnp.minimum(limits.min(), cold_dt), 1.8*model.step_fraction/freq)
        dt = s.fraction*jnp.minimum(jnp.minimum(stop-s.t, horizon), short)
        xn = move(dt)
        U, C, left, a = exchange(s.U, s.C, s.x, .5*dt, gravity, model, cooling, time=s.t)
        gas, flux, impulse, loss, _, change, ok, _ = split_step(
            U, s.x, xn, dt, src, cooling, transport, gravity, reservoir)
        inject = source(.5*(s.x+xn), gravity, rsrc, model)
        cold = cold_flow.transport_step(C, s.x, xn, dt, inject, gravity, hc, reservoir is not None)
        U, C, right, b = exchange(gas, cold.C, xn, .5*dt, gravity, model, cooling, time=s.t+.5*dt)
        peak = jnp.maximum(a, b)
        ok &= cold.ok & (s.t+dt > s.t) & (change.max() <= thermal_limit)
        ok &= (peak <= model.step_fraction) & valid(primitives(U, xn, gravity))
        ok &= jnp.all(jnp.isfinite(C)) & jnp.all(C[..., 0] >= 0.)
        ok &= jnp.all(C[..., 4] >= 0.) & jnp.all((C[..., 4] > 0.) | (C[..., 0] == 0.))
        ok &= jnp.all((C[..., 3] >= -1.e-10*C[..., 0]) & (C[..., 3] <= (1.+1.e-10)*C[..., 0]))
        transfer = jax.tree.map(lambda total, l, r: total+l+r, s.transfer, left, right)
        take = s._replace(
            t=s.t+dt, x=xn, U=U, C=C, steps=s.steps+1, fraction=1.,
            rad=s.rad+loss, out=s.out+(flux[-1]-flux[0]), force=s.force+impulse.sum(),
            peaks=jnp.maximum(s.peaks, change.max(1)), caps=target*dt/change.max(0),
            cold_outward=s.cold_outward+cold.outward, cold_force=s.cold_force+cold.force,
            cold_injected=s.cold_injected+dt*inject.reshape(-1, 5).sum(0),
            cold_merged=s.cold_merged+cold.merged.sum(),
            cold_gravity_error=s.cold_gravity_error+cold.gravity_error.sum(),
            transfer=transfer, exchange_peak=jnp.maximum(s.exchange_peak, peak))
        retry = s._replace(retries=s.retries+1, fraction=.5*s.fraction)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used+ok.astype(int)

    return step


def snapshot(s, q, model):
    """The cloud volume fraction tests the dilute-cloud assumption."""
    classes = dict(cold_classes=s.C) if s.C.ndim == 3 else {}
    C = s.C.sum(0) if classes else s.C
    filling = (C[:, 0]/s.U[:, 0]) * (model.temperature*q[:, 0]/q[:, 2])
    return dict(**classes, cold_U=C, cloud_filling=filling, cold_injected=s.cold_injected,
                cold_outward=s.cold_outward, cold_force=s.cold_force,
                cold_merged=s.cold_merged, cold_gravity_error=s.cold_gravity_error,
                exchange_peak=s.exchange_peak, **s.transfer._asdict())


def check_filling(run):
    """Flag loss of the dilute limit in the saved snapshots, leaving the run intact."""
    filling = run["cloud_filling"]
    it, cell = np.unravel_index(np.argmax(filling), filling.shape)
    peak = filling[it, cell]
    if not np.isfinite(peak) or peak >= .1:
        warnings.warn(
            f"Cold volume fraction reaches {peak:.4g} at t={run['t'][it]:.6g}, "
            f"cell {cell}. Check the dilute-cloud assumption. Values above one "
            "are physically inconsistent.", RuntimeWarning, stacklevel=2)


def budgets(run, model):
    """Separate the exchange defect from boundary, source and radiative budgets."""
    check_filling(run)
    total = run["cold_U"].sum(axis=1)
    net = total-total[0] - run["cold_injected"] + run["cold_outward"]
    net[:, 1] -= run["cold_force"]
    net[:, 2] += run["mix_radiated"] + run["cold_merged"] + run["cold_gravity_error"]
    net[:, 4] += run["cloud_destroyed"] + run["cloud_coagulated"] - run["cloud_fragmented"]
    run["hot_residual"] = run["residual"] - run["hot_exchange"]
    run["residual"] += net[:, :4]
    net[:, :4] += run["hot_exchange"]
    run["cold_residual"] = net
    run.update({"cloud_"+k: v for k, v in model.metadata().items()})
