"""Coupled ALE evolution of a diffuse gas and pressure-confined cold clouds."""

from collections import namedtuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import cold_flow
from .advance import State, THERMAL_LIMIT, THERMAL_TARGET, split_step, valid, wave_limits
from .clouds import Clouds, Sizes, coupled_rates, sphere_measure
from .cloud_sources import (CP, _launch_mass, _sum_classes, cloud_temperature, exchange_cells,
                            frequency, frequency_cells)
from .physics import potential
from .radial import centers, primitives, volumes

Transfer = namedtuple("Transfer", "hot_exchange cloud_grown cloud_shed drag_impulse mix_radiated "
                                  "cloud_dissolved cloud_destroyed cloud_fragmented cloud_coagulated "
                                  "cloud_collision_loss cloud_projection_loss", defaults=(0., 0.))
CoupledState = namedtuple("CoupledState", State._fields + (
    "C", "cold_outward", "cold_force", "cold_injected", "cold_merged", "cold_gravity_error",
    "transfer", "exchange_peak"))


def population(M, v, x, gravity, model):
    """Divide the shell mass M among launch classes. Initially no wind tracer."""
    if isinstance(model.mass, Sizes):
        M = jnp.asarray(model.mass.weights)[:, None]*M
    energy = CP*model.temperature + .5*v**2 + potential(centers(x), *gravity)
    C = jnp.stack((M, M*v, M*energy, jnp.zeros_like(M), M/_launch_mass(model)), axis=-1)
    if model.stretching:
        C = jnp.concatenate((C, sphere_measure(C)[..., None]), axis=-1)
    return C


def source(x, gravity, rsrc, model):
    """Volume-weighted loading in an annulus, including partly covered shells."""
    if not model.mdot:
        return population(jnp.zeros(len(x)-1), 0., x, gravity, model)

    def fraction(inner, outer):
        overlap = volumes(jnp.clip(x, rsrc*inner, rsrc*outer))
        return overlap/overlap.sum()

    if isinstance(model.mass, Sizes) and model.mass.annuli is not None:
        share = jax.vmap(fraction)(*jnp.asarray(model.mass.annuli).T)
        share = jnp.where(jnp.asarray(model.mass.weights)[:, None] > 0., share, 0.)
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


def exchange(U, C, x, dt, gravity, model, cooling, *, time=0., geometry=None, resolved=False):
    """Local exchange. With resolved=True, keep one tally per cell."""
    volume, r = cold_flow._metrics(x, geometry)
    surface = C[..., 5] if model.stretching else None
    gas, cold, ledger, peak = exchange_cells(U[:, :4], C[..., :5], volume, potential(r, *gravity), dt,
                                             model, cooling, position=r, time=time, surface=surface)
    if model.stretching:
        cold = jnp.concatenate((cold, ledger.surface[..., None]), axis=-1)
    G, L = _sum_classes(ledger.grow), _sum_classes(ledger.loss)
    tally = Transfer(ledger.hot, G, L, _sum_classes(ledger.drag), _sum_classes(ledger.radiation),
                     _sum_classes(ledger.remnant[..., 0]), _sum_classes(ledger.remnant[..., 4]),
                     ledger.fragment, ledger.coagulate, ledger.collision_loss, ledger.projection_loss)
    if not resolved:
        tally = jax.tree.map(lambda a: a.sum(0), tally)
    if U.shape[1] > 4:
        # Legacy specific turbulent moments are dilute on stripping and
        # drop out with the condensing gas. They store no extra energy.
        retained = 1.-G/(U[:, 0]+.5*L)
        gas = jnp.column_stack((gas, retained[:, None]*U[:, 4:]))
    return gas, cold, tally, peak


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
        surface = s.C[..., 5] if model.stretching else None
        r, counts = coupled_rates(q, s.C[..., :5], model, cooling, volume=volumes(s.x),
                                  position=centers(s.x), time=s.t, surface=surface)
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
            cold_outward=s.cold_outward+cold.outward[:5], cold_force=s.cold_force+cold.force,
            cold_injected=s.cold_injected+dt*inject[..., :5].reshape(-1, 5).sum(0),
            cold_merged=s.cold_merged+cold.merged.sum(),
            cold_gravity_error=s.cold_gravity_error+cold.gravity_error.sum(),
            transfer=transfer, exchange_peak=jnp.maximum(s.exchange_peak, peak))
        retry = s._replace(retries=s.retries+1, fraction=.5*s.fraction)
        return jax.lax.cond(ok, lambda: take, lambda: retry), rows, used+ok.astype(int)

    return step


def snapshot(s, q, model):
    """The cloud volume fraction tests the dilute-cloud assumption."""
    C = s.C[..., :5]
    classes = dict(cold_classes=C) if C.ndim == 3 else {}
    C = C.sum(0) if classes else C
    if model.stretching:
        classes["cloud_surface"] = s.C[..., 5]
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
    net[:, 2] += run["cloud_collision_loss"] + run["cloud_projection_loss"]
    net[:, 4] += run["cloud_destroyed"] + run["cloud_coagulated"] - run["cloud_fragmented"]
    run["hot_residual"] = run["residual"] - run["hot_exchange"]
    run["residual"] += net[:, :4]
    net[:, :4] += run["hot_exchange"]
    run["cold_residual"] = net
    run.update({"cloud_"+k: v for k, v in model.metadata().items()})
