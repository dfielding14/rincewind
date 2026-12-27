"""Coupled ALE evolution of a diffuse gas and pressure-confined cold clouds."""

from collections import namedtuple
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from . import budgets as moving_budgets, cold_flow, flux_memory, stirred
from .advance import State, THERMAL_LIMIT, THERMAL_TARGET, _split_step, face_budgets, valid, wave_limits
from .cascade import Cascade
from .clouds import Clouds, Sizes, sphere_measure
from .cloud_sources import (CP, _launch_mass, _sum_classes, cloud_temperature, exchange_cells,
                            frequency, frequency_cells)
from .physics import potential
from .radial import centers, primitives, volumes

Transfer = namedtuple("Transfer", "hot_exchange cloud_grown cloud_shed drag_impulse mix_radiated "
                                  "cloud_dissolved cloud_destroyed cloud_fragmented cloud_coagulated "
                                  "cloud_collision_loss cloud_projection_loss", defaults=(0., 0.))
# C has the four gas fields followed by cloud number. Multiple streams add a
# leading class axis so each has its own velocity even in the same shell.
CoupledState = namedtuple("CoupledState", State._fields + (
    "C", "cold_outward", "cold_force", "cold_injected", "cold_merged", "cold_gravity_error",
    "transfer", "exchange_peak", "launch_hot_exchange", "moving_hot_exchange",
    "mix_shell_radiated"), defaults=(None, None, None))


def population(M, v, x, gravity, model, *, geometry=None):
    """Divide the shell mass M among launch classes. Initially no wind tracer."""
    if isinstance(model.mass, Sizes):
        M = jnp.asarray(model.mass.weights)[:, None]*M
    energy = CP*model.temperature + .5*v**2 + potential(centers(x, geometry), *gravity)
    C = jnp.stack((M, M*v, M*energy, jnp.zeros_like(M), M/_launch_mass(model)), axis=-1)
    if model.stretching:
        C = jnp.concatenate((C, sphere_measure(C)[..., None]), axis=-1)
    return C


def source(x, gravity, rsrc, model, *, geometry=None):
    """Volume-weighted loading in an annulus, including partly covered shells."""
    if not model.mdot:
        return population(jnp.zeros(len(x)-1), 0., x, gravity, model, geometry=geometry)

    def fraction(inner, outer):
        overlap = volumes(jnp.clip(x, rsrc*inner, rsrc*outer), geometry)
        return overlap/overlap.sum()

    if isinstance(model.mass, Sizes) and model.mass.annuli is not None:
        share = jax.vmap(fraction)(*jnp.asarray(model.mass.annuli).T)
        share = jnp.where(jnp.asarray(model.mass.weights)[:, None] > 0., share, 0.)
    else:
        share = fraction(model.launch_inner, model.launch_outer)
    # population applies the class mass fractions to these spatial weights.
    return population(model.mdot*share, cold_flow.launch_velocity(model), x, gravity, model, geometry=geometry)


def initial(state, gravity, model, cold_profile, *, geometry=None):
    x = state.x
    C = population(jnp.zeros(len(x)-1), 0., x, gravity, model, geometry=geometry)
    if cold_profile is not None:
        cold = np.asarray(cold_profile(np.asarray(centers(x, geometry))), float)
        if cold.shape != (len(x)-1, 2) or not np.isfinite(cold).all() or np.any(cold[:, 0] < 0):
            raise ValueError("cold_profile(r) must give finite (density >= 0, velocity) per shell")
        C = population(cold[:, 0]*volumes(x, geometry), cold[:, 1], x, gravity, model,
                       geometry=geometry)
    launch = jnp.zeros(4) if state.budgets is not None and len(state.budgets) > 1 else None
    moving = jnp.zeros((len(state.moving.faces), 4)) if state.moving is not None else None
    return CoupledState(*state, C, jnp.zeros(5), 0., jnp.zeros(5), 0., 0.,
                        Transfer(jnp.zeros(4), 0., 0., 0., 0., 0., 0., 0., 0.), 0.,
                        launch, moving, jnp.zeros_like(state.rad))


def exchange(U, C, x, dt, gravity, model, cooling, *, time=0., geometry=None,
             resolved=False, turbulence=None, wake=None, confinement=False):
    """Local exchange. With resolved=True, keep one tally per cell."""
    volume, r = cold_flow._metrics(x, geometry)
    KL = stirred.eddies(U, turbulence)
    gas, cold, ledger, peak = exchange_cells(
        U[:, :4], C[..., :5], volume, potential(r, *gravity), dt, model, cooling,
        position=r, time=time, KL=KL, wake=wake, confinement=confinement,
        surface=C[..., 5] if model.stretching else None)
    if model.stretching:
        cold = jnp.concatenate((cold, ledger.surface[..., None]), axis=-1)
    G, L = _sum_classes(ledger.grow), _sum_classes(ledger.loss)
    tally = Transfer(ledger.hot, G, L, _sum_classes(ledger.drag), _sum_classes(ledger.radiation),
                     _sum_classes(ledger.remnant[..., 0]), _sum_classes(ledger.remnant[..., 4]),
                     ledger.fragment, ledger.coagulate, ledger.collision_loss, ledger.projection_loss)
    if not resolved:
        tally = jax.tree.map(lambda a: a.sum(0), tally)
    if KL is not None:
        J = U[:, 4+turbulence.width:-5]
        if turbulence.flux_memory:
            J = flux_memory.exchange(J, U[:, 0], gas[:, 0], G, L)
        # Work, drag heat, wake injection, dropout and limiter heat.
        gas = jnp.column_stack((gas, ledger.KL, J, U[:, -5:-3],
                                U[:, -3]+_sum_classes(ledger.wake_energy),
                                U[:, -2]+_sum_classes(ledger.dropout), U[:, -1]))
    elif U.shape[1] > 4:
        # Legacy specific turbulent moments are dilute on stripping and
        # drop out with the condensing gas. They store no extra energy.
        retained = 1.-G/(U[:, 0]+.5*L)
        gas = jnp.column_stack((gas, retained[:, None]*U[:, 4:]))
    return gas, cold, tally, peak


def timestepper(motion, src, vmax, gravity, reservoir, cooling, transport, cfl,
                rsrc, model, thermal_limit, *, reference=None, geometry=None,
                turbulence=None, wake=None, confinement=False):
    """Strang split the coupled update on one adaptive clock with full rollback."""
    hc = CP*model.temperature
    target = THERMAL_TARGET * thermal_limit/THERMAL_LIMIT
    start = int(jnp.count_nonzero(src[:, 0]))
    cascade = isinstance(turbulence, Cascade)
    options = dict(geometry=geometry, resolved=True, turbulence=turbulence, wake=wake,
                   confinement=confinement)

    def step(s, stop, rows, used):
        probes = None if s.moving is None else s.moving.faces
        q = primitives(s.U, s.x, gravity, geometry)
        w, horizon, move = motion(s.t, s.x, q, **stirred.shell_options(s.U, s.x, turbulence, geometry))
        limits = jnp.minimum(wave_limits(q, s.x, w, cfl, turbulence), s.caps)
        if vmax:
            limits = limits.at[0].min(cfl*(s.x[1]-s.x[0])/vmax)
        if model.mdot:
            limits = jnp.minimum(limits, cold_flow.launch_limits(model, s.x, w, rsrc, cfl))
        cold_dt = cold_flow.wave_limit(s.C, s.x, w, gravity, cfl, 0., geometry=geometry)
        r = centers(s.x, geometry)
        freq = frequency_cells(s.U[:, :4], s.C[..., :5], volumes(s.x, geometry), potential(r, *gravity),
                               model, cooling, position=r, time=s.t, wake=wake,
                               KL=stirred.eddies(s.U, turbulence), confinement=confinement,
                               surface=s.C[..., 5] if model.stretching else None)
        short = jnp.minimum(jnp.minimum(limits.min(), cold_dt), 1.8*model.step_fraction/freq)
        dt = s.fraction*jnp.minimum(jnp.minimum(stop-s.t, horizon), short)
        xn = move(dt)
        U, C, left, a = exchange(s.U, s.C, s.x, .5*dt, gravity, model, cooling,
                                 time=s.t, **options)
        gas, flux, impulse, loss, heat, change, ok, _, measured = _split_step(
            U, s.x, xn, dt, src, cooling, transport, gravity, reservoir, probes,
            geometry=geometry, turbulence=turbulence)
        inject = source(.5*(s.x+xn), gravity, rsrc, model, geometry=geometry)
        cold = cold_flow.transport_step(C, s.x, xn, dt, inject, gravity, hc,
                                        reservoir is not None, geometry=geometry)
        U, C, right, b = exchange(gas, cold.C, xn, .5*dt, gravity, model, cooling,
                                  time=s.t+.5*dt, **options)
        peak = jnp.maximum(a, b)
        ok &= cold.ok & (s.t+dt > s.t) & (change.max() <= thermal_limit)
        ok &= (peak <= model.step_fraction) & valid(primitives(stirred.thermal(U, turbulence), xn,
                                                               gravity, geometry))
        if cascade:
            ok &= jnp.all(stirred.eddies(U, turbulence) >= 0.) & jnp.all(jnp.isfinite(U[:, 4:]))
        ok &= jnp.all((left.mix_radiated >= 0.) & (right.mix_radiated >= 0.))
        ok &= jnp.all(jnp.isfinite(C)) & jnp.all(C[..., 0] >= 0.)
        ok &= jnp.all(C[..., 4] >= 0.) & jnp.all((C[..., 4] > 0.) | (C[..., 0] == 0.))
        ok &= jnp.all((C[..., 3] >= -1.e-10*C[..., 0]) & (C[..., 3] <= (1.+1.e-10)*C[..., 0]))
        transfer = jax.tree.map(lambda total, l, r: total+l.sum(0)+r.sum(0), s.transfer, left, right)

        # Exchange is a cell source. Charge both half steps to the old
        # cuts, then move the cuts using the final gas inventories.
        hot = left.hot_exchange + right.hot_exchange
        launch, interior, moving = s.launch_hot_exchange, s.moving_hot_exchange, s.moving
        if launch is not None:
            launch += hot[:start].sum(0)
        if moving is not None:
            i = jnp.arange(len(U))
            inside = (i >= start) & (i < probes[:, None])
            interior += inside @ hot
            moving = moving_budgets.advance(moving, xn, U[:, :4], loss, measured, start,
                                            gravity, cooling, reference, geometry=geometry,
                                            **stirred.shell_options(U, xn, turbulence, geometry))
        take = s._replace(
            t=s.t+dt, x=xn, U=U, C=C, steps=s.steps+1, fraction=1.,
            rad=s.rad+loss, out=s.out+(flux[-1]-flux[0]), force=s.force+impulse.sum(),
            budgets=face_budgets(s.budgets, start, flux, heat), moving=moving,
            launch_hot_exchange=launch, moving_hot_exchange=interior,
            peaks=jnp.maximum(s.peaks, change.max(1)), caps=target*dt/change.max(0),
            cold_outward=s.cold_outward+cold.outward[:5], cold_force=s.cold_force+cold.force,
            cold_injected=s.cold_injected+dt*inject[..., :5].reshape(-1, 5).sum(0),
            cold_merged=s.cold_merged+cold.merged.sum(),
            cold_gravity_error=s.cold_gravity_error+cold.gravity_error.sum(),
            mix_shell_radiated=s.mix_shell_radiated+left.mix_radiated+right.mix_radiated,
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
    row = dict(**classes, cold_U=C, cloud_filling=filling, cold_injected=s.cold_injected,
               cold_outward=s.cold_outward, cold_force=s.cold_force,
               cold_merged=s.cold_merged, cold_gravity_error=s.cold_gravity_error,
               mix_shell_radiated=s.mix_shell_radiated,
               exchange_peak=s.exchange_peak, **s.transfer._asdict())
    row["mix_radiated"] = s.mix_shell_radiated.sum()
    if s.launch_hot_exchange is not None:
        row["launch_hot_exchange"] = s.launch_hot_exchange
    if s.moving_hot_exchange is not None:
        row["moving_hot_exchange"] = s.moving_hot_exchange
    return row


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

    def change(key):
        # A refined run keeps cumulative transfers from the parent grid.
        return run[key]-run[key][0]

    total = run["cold_U"].sum(axis=1)
    net = total-total[0] - change("cold_injected") + change("cold_outward")
    net[:, 1] -= change("cold_force")
    net[:, 2] += change("cold_merged") + change("cold_gravity_error")
    net[:, 2] += change("cloud_collision_loss") + change("cloud_projection_loss")
    # Energy removed from the hot phase can either enter clouds or escape
    # as mixing radiation. The rest of the exchange cancels between phases.
    cold = -run["hot_exchange"]
    cold[:, 2] -= run["mix_radiated"]
    number = run["cloud_fragmented"] - run["cloud_coagulated"] - run["cloud_destroyed"]
    run["cold_exchange"] = np.column_stack((cold, number))
    run["hot_residual"] = run["residual"] - change("hot_exchange")
    run["cold_residual"] = net - change("cold_exchange")
    run["residual"] += net[:, :4]
    run["residual"][:, 2] += change("mix_radiated")
    run.update({"cloud_"+k: v for k, v in model.metadata().items()})
