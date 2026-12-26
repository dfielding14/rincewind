"""Coupled ALE evolution of a diffuse gas and pressure-confined cold clouds."""

from collections import namedtuple
from dataclasses import asdict

import jax
import jax.numpy as jnp
import numpy as np

from . import cold_flow
from .advance import State, THERMAL_LIMIT, THERMAL_TARGET, split_step, valid, wave_limits
from .clouds import Clouds, rates
from .physics import GAMMA, potential
from .radial import centers, primitives, volumes

CP = GAMMA/(GAMMA-1)
Transfer = namedtuple("Transfer", "hot_exchange cloud_grown cloud_shed drag_impulse mix_radiated "
                                  "cloud_dissolved cloud_destroyed")
CoupledState = namedtuple("CoupledState", State._fields + (
    "C", "cold_outward", "cold_force", "cold_injected", "cold_merged", "cold_gravity_error",
    "transfer", "exchange_peak"))


def population(M, v, x, gravity, model):
    """Extensive state for clouds with a common individual mass and zero wind tracer."""
    energy = CP*model.temperature + .5*v**2 + potential(centers(x), *gravity)
    return jnp.column_stack((M, M*v, M*energy, jnp.zeros_like(M), M/model.mass))


def source(x, gravity, rsrc, model):
    """Volume-weighted loading in an annulus, including partly covered shells."""
    if not model.mdot:
        return jnp.zeros((len(x)-1, 5))
    overlap = volumes(jnp.clip(x, rsrc*model.launch_inner, rsrc*model.launch_outer))
    return population(model.mdot*(overlap/overlap.sum()), model.velocity, x, gravity, model)


def initial(state, gravity, model, cold_profile):
    x = state.x
    C = jnp.zeros((len(x)-1, 5))
    if cold_profile is not None:
        cold = np.asarray(cold_profile(np.asarray(centers(x))), float)
        if cold.shape != (len(C), 2) or not np.isfinite(cold).all() or np.any(cold[:, 0] < 0):
            raise ValueError("cold_profile(r) must give finite (density >= 0, velocity) per shell")
        C = population(cold[:, 0]*volumes(x), cold[:, 1], x, gravity, model)
    return CoupledState(*state, C, jnp.zeros(5), 0., jnp.zeros(5), 0., 0.,
                        Transfer(jnp.zeros(4), 0., 0., 0., 0., 0., 0.), 0.)


def frequency(q, Mh, C, r, hc):
    """Bound gross mass transfer, slip damping and hot internal-energy change."""
    slip = q[:, 1] - cold_flow.velocity(C)
    Mc = jnp.where(C[:, 0] > 0., C[:, 0], 1.)
    inertia = r.grow+r.loss + abs(r.drag)/jnp.where(slip != 0., abs(slip), 1.)
    e = q[:, 2]/((GAMMA-1)*q[:, 0])
    heat = r.loss*(hc + .5*slip**2) + r.drag*slip
    return jnp.maximum(inertia/Mh + inertia/Mc, (GAMMA*r.grow+heat/e)/Mh).max()


def exchange(U, C, x, dt, gravity, model, cooling):
    """Midpoint FB22 exchange at fixed shell volume and potential.

    The caller rejects trials whose returned fractional change exceeds
    model.step_fraction. Donors exchange enthalpy and momentum in both
    directions even at zero net mass transfer.
    """
    q = primitives(U, x, gravity)
    rho, vh, p, zh = q.T
    Mh, Mc = U[:, 0], C[:, 0]
    safe = jnp.where(Mc > 0., Mc, 1.)
    vc, zc = C[:, 1]/safe, C[:, 3]/safe
    slip = vh-vc
    hc = CP*model.temperature
    phi = potential(centers(x), *gravity)

    # Predict the pressure, velocities and masses used by the midpoint rates.
    r = rates(q, C, model, cooling)
    freq = frequency(q, Mh, C, r, hc)
    g, l, d = (.5*dt*value for value in r[:3])
    hm, cm = Mh+l-g, Mc+g-l
    vm = vc+(g*slip+d)/safe
    heat = l*(hc+.5*slip**2) - g*CP*p/rho + d*slip
    qm = jnp.column_stack((rho*(hm/Mh), vh-(l*slip+d)/Mh,
                           p+(GAMMA-1)*heat/volumes(x), zh))
    Cm = C.at[:, 0].set(cm).at[:, 1].set(cm*vm)
    r = rates(qm, Cm, model, cooling)
    peak = dt*jnp.maximum(freq, frequency(qm, hm, Cm, r, hc))
    G, L, D = (dt*value for value in r[:3])
    dm = G-L

    # v* = (sqrt(M) v + sqrt(M') v') / (sqrt(M) + sqrt(M')) gives
    # delta K = v* delta P - v*^2 delta M/2 exactly for either phase.
    # Solve delta P_c = G vh* - L vc* + D with delta P_h = -delta P_c.
    ah = (Mh-dm) + jnp.sqrt(Mh)*jnp.sqrt(Mh-dm)
    ac = (safe+dm) + jnp.sqrt(safe)*jnp.sqrt(safe+dm)
    gh, lc = G/ah, L/ac
    correction = -(L*gh+G*lc)/(1.+gh+lc)
    extra = correction*slip + D/(1.+gh+lc)
    dp = G*vh - L*vc + extra
    dw = G*zh - L*zc + correction*(zh-zc)
    hstar = vh-(L*slip+extra)/ah
    cstar = vc+(G*slip+extra)/ac
    de = cstar*dp + (hc+phi-.5*cstar**2)*dm
    radiation = G*(CP*qm[:, 2]/qm[:, 0] - hc + .5*(hstar-cstar)**2)
    delta = jnp.column_stack((dm, dp, de, dw))
    C = C.at[:, :4].add(delta)
    hot = (-delta).at[:, 2].add(-radiation)

    # Return the remnant and its tracer, momentum and energy before removing N.
    destroyed = (C[:, 4] > 0.) & (C[:, 0] <= model.destroy_fraction*model.mass*C[:, 4])
    remnant = jnp.where(destroyed[:, None], C, 0.)
    hot += remnant[:, :4]
    tallies = Transfer(hot.sum(0), G.sum(), L.sum(), D.sum(), radiation.sum(),
                       remnant[:, 0].sum(), remnant[:, 4].sum())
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
        freq = frequency(q, s.U[:, 0], s.C, rates(q, s.C, model, cooling), hc)
        short = jnp.minimum(jnp.minimum(limits.min(), cold_dt), 1.8*model.step_fraction/freq)
        dt = s.fraction*jnp.minimum(jnp.minimum(stop-s.t, horizon), short)
        xn = move(dt)
        U, C, left, a = exchange(s.U, s.C, s.x, .5*dt, gravity, model, cooling)
        gas, flux, impulse, loss, _, change, ok, _ = split_step(
            U, s.x, xn, dt, src, cooling, transport, gravity, reservoir)
        inject = source(.5*(s.x+xn), gravity, rsrc, model)
        cold = cold_flow.transport_step(C, s.x, xn, dt, inject, gravity, hc, reservoir is not None)
        U, C, right, b = exchange(gas, cold.C, xn, .5*dt, gravity, model, cooling)
        peak = jnp.maximum(a, b)
        ok &= cold.ok & (s.t+dt > s.t) & (change.max() <= thermal_limit)
        ok &= (peak <= model.step_fraction) & valid(primitives(U, xn, gravity))
        ok &= jnp.all(jnp.isfinite(C)) & jnp.all(C[:, 0] >= 0.)
        ok &= jnp.all((C[:, 3] >= -1.e-10*C[:, 0]) & (C[:, 3] <= (1.+1.e-10)*C[:, 0]))
        transfer = jax.tree.map(lambda total, l, r: total+l+r, s.transfer, left, right)
        take = s._replace(
            t=s.t+dt, x=xn, U=U, C=C, steps=s.steps+1, fraction=1.,
            rad=s.rad+loss, out=s.out+(flux[-1]-flux[0]), force=s.force+impulse.sum(),
            peaks=jnp.maximum(s.peaks, change.max(1)), caps=target*dt/change.max(0),
            cold_outward=s.cold_outward+cold.outward, cold_force=s.cold_force+cold.force,
            cold_injected=s.cold_injected+dt*inject.sum(0), cold_merged=s.cold_merged+cold.merged.sum(),
            cold_gravity_error=s.cold_gravity_error+cold.gravity_error.sum(),
            transfer=transfer, exchange_peak=jnp.maximum(s.exchange_peak, peak))
        retry = s._replace(retries=s.retries+1, fraction=.5*s.fraction)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used+ok.astype(int)

    return step


def snapshot(s, q, model):
    """The cloud volume fraction tests the dilute-cloud assumption."""
    filling = (s.C[:, 0]/s.U[:, 0]) * (model.temperature*q[:, 0]/q[:, 2])
    return dict(cold_U=s.C, cloud_filling=filling, cold_injected=s.cold_injected,
                cold_outward=s.cold_outward, cold_force=s.cold_force,
                cold_merged=s.cold_merged, cold_gravity_error=s.cold_gravity_error,
                exchange_peak=s.exchange_peak, **s.transfer._asdict())


def budgets(run, model):
    """Separate the exchange defect from boundary, source and radiative budgets."""
    total = run["cold_U"].sum(axis=1)
    net = total-total[0] - run["cold_injected"] + run["cold_outward"]
    net[:, 1] -= run["cold_force"]
    net[:, 2] += run["mix_radiated"] + run["cold_merged"] + run["cold_gravity_error"]
    net[:, 4] += run["cloud_destroyed"]
    run["hot_residual"] = run["residual"] - run["hot_exchange"]
    run["residual"] += net[:, :4]
    net[:, :4] += run["hot_exchange"]
    run["cold_residual"] = net
    run.update({"cloud_"+k: v for k, v in asdict(model).items()})
