"""A continuously driven spherical wind bubble on a moving mesh."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import budgets
from .advance import THERMAL_LIMIT, State, timestepper
from .checkpoint import check_clouds, load, lock, save
from .cli import common_options, run_and_save
from .history import BATCH, COLUMNS, history_file
from .inflow import reservoir, sonic_flow
from .mesh import grid, redistribute, stationary, tracer_contact
from .parcels import parcel_data, tracker
from .physics import GAMMA, Cooling, Transport, potential
from .radial import centers, primitives, volumes
from .riemann import conserved


def density_reference(profile, rin, rout):
    """Tabulate undisturbed inflow density for comparison on the moving grid."""
    density = jnp.asarray(profile(np.geomspace(rin, rout, 1025))[:, 0])

    def reference(r):
        u = jnp.log(r/rin)*(len(density)-1)/np.log(rout/rin)
        j = jnp.clip(u.astype(int), 0, len(density)-2)
        return density[j] + (u-j)*(density[j+1]-density[j])

    return reference


def initial_state(x, q, gravity, rsrc, mdot, pdot, power):
    """Shell integrals of mass, momentum, total energy and wind mass."""
    n = len(q)
    volume = volumes(x)
    r = centers(x)
    phi = potential(r, *gravity)
    gas = conserved(jnp.asarray(q), GAMMA)
    gas = gas.at[:, 2].add(gas[:, 0]*phi)
    U = volume[:, None]*jnp.column_stack((gas, jnp.zeros(n)))
    state = State(t=0., x=x, U=U, rad=jnp.zeros(n), out=jnp.zeros(4), force=0.,
                  steps=0, substeps=0, retries=0, peaks=jnp.zeros(2), caps=jnp.full(n, jnp.inf), fraction=1.)
    if not mdot:
        return state, jnp.zeros_like(U)

    # Uniform volume injection. Each unit of new mass also carries local Phi.
    weight = jnp.where(r < rsrc, volume, 0.)
    rates = weight[:, None]/weight.sum()*jnp.array([mdot, pdot, power, mdot])
    return state, rates.at[:, 2].add(rates[:, 0]*phi)


def heat_transport(conductivity, diffusivity, spitzer, saturation):
    """Check the heat flux coefficients and skip the conduction solve if all are zero."""
    if not callable(conductivity) and not 0 <= conductivity < np.inf:
        raise ValueError("Conductivity must be nonnegative and finite")
    if not all(0 <= value < np.inf for value in (diffusivity, spitzer, saturation)):
        raise ValueError("Use nonnegative finite diffusivity, Spitzer coefficient and saturation parameter")
    if saturation and not spitzer:
        raise ValueError("Saturation applies only to positive Spitzer conductivity")
    if conductivity or diffusivity or spitzer:
        return Transport(conductivity, diffusivity, spitzer, saturation)
    return None


def simulate(mdot=.01, pdot=.14, power=1., *, fixed=False, sonic=None, vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             diffusivity=0., spitzer=0., saturation=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35, history=None,
             field_cells=0., cooling_cells=16., inflow_cells=0., precursor_cells=0, perturb=None, parcel_edges=None,
             face_budgets=False, moving_budgets=False, subcycle_enabled=True, thermal_limit=THERMAL_LIMIT, progress=None,
             checkpoint=None, checkpoint_minutes=np.inf, _refinement=None,
             clouds=None, cold_profile=None):
    """Return snapshots and integrated source, boundary, force and cooling budgets.

    Use rho0 and p0 for static gas, or sonic for a gravitational cooling flow.
    Set all injection rates to zero for a wind-off control. Optional perturb(r, q)
    returns perturbed (rho, radial velocity, pressure) after building the steady state.
    Optional parcel_edges are bins in cumulative ambient mass, in code units.
    face_budgets records cumulative fluxes toward increasing radius at the sink
    and (when powered) the source edge. moving_budgets adds the hot wind, cold
    shell and exterior contact budgets and enables face_budgets for winds.
    progress(t, steps, seconds) runs on the
    host at each output, including the initial state after compilation.
    checkpoint is a folder from checkpoint.claim(). Outputs already saved there are
    read instead of computed. bubble() claims the folder for you. checkpoint_minutes
    also saves between outputs, once this much time has passed since the last save.
    clouds=rincewind.clouds.Clouds(...) enables two-way coupling on one clock.
    cold_profile(r) optionally supplies (mean cold density, velocity) per shell.
    """
    off = mdot == pdot == power == 0
    if clouds is not None:
        from . import multiphase
        if not isinstance(clouds, multiphase.Clouds):
            raise TypeError("clouds must be a rincewind.clouds.Clouds model")
        if (parcel_edges is not None or face_budgets or moving_budgets or history is not None
                or _refinement is not None):
            raise ValueError("clouds cannot use parcel, face or moving budgets, history or checkpoint refinement")
        if checkpoint is not None and cold_profile is not None:
            raise ValueError("Cannot serialize cold_profile for a checkpoint")
        if clouds.mdot and not rin <= clouds.launch_inner*rsrc < clouds.launch_outer*rsrc <= rout:
            raise ValueError("Cloud launch annulus must be inside the domain")
        if clouds.mdot and any(c.launch_inner*rsrc >= c.launch_outer*rsrc for c in clouds.classes()):
            raise ValueError("A cloud launch annulus has zero width at this source radius")
        subcycle_enabled = False
    elif cold_profile is not None:
        raise ValueError("cold_profile requires a clouds model")
    if checkpoint is not None:
        check_clouds(checkpoint, clouds)
    if moving_budgets and off:
        raise ValueError("Moving budgets require a powered wind")
    face_budgets = face_budgets or moving_budgets
    if not (np.isfinite([mdot, pdot, power]).all()
            and (off or (mdot > 0 and power > 0 and 0 <= pdot <= np.sqrt(2*mdot*power)))):
        raise ValueError("Use all-zero injection or positive wind mass and energy with 0 <= pdot <= sqrt(2 mdot power)")
    if not (0 < rin < rsrc < rout < np.inf and 0 < cfl <= .5 and 0 < end < np.inf
            and isinstance(n, (int, np.integer)) and n >= 16 and isinstance(frames, (int, np.integer)) and frames >= 1
            and 0 < rho0 < np.inf and 0 < p0 < np.inf):
        raise ValueError("Check radii, atmosphere, resolution, end time and CFL")
    if not 0 < thermal_limit <= THERMAL_LIMIT:
        raise ValueError(f"Require 0 < thermal_limit <= {THERMAL_LIMIT}")
    if not checkpoint_minutes >= 0 or (checkpoint is None and checkpoint_minutes < np.inf):
        raise ValueError("checkpoint_minutes must be nonnegative and needs a checkpoint folder")

    transport = heat_transport(conductivity, diffusivity, spitzer, saturation)
    if not (0 <= field_cells < np.inf and 0 < cooling_cells < np.inf):
        raise ValueError("Use nonnegative field_cells and positive cooling_cells")
    if fixed and field_cells:
        raise ValueError("A stationary grid cannot track the Field length")
    if field_cells and (cooling is None or transport is None):
        raise ValueError("On-the-fly refinement needs cooling and conduction")
    if not isinstance(precursor_cells, (int, np.integer)) or not 0 <= precursor_cells <= n//32:
        raise ValueError("precursor_cells must be an integer between zero and n//32")
    if precursor_cells and (off or not field_cells or not diffusivity or conductivity or spitzer):
        raise ValueError("precursor_cells needs a powered wind, field_cells and pure thermal diffusivity")
    if not 0 <= inflow_cells < np.inf or (inflow_cells and sonic is None):
        raise ValueError("inflow_cells requires a cooling flow and a nonnegative finite target")

    if sonic is None:
        profile, inflow, vc = None, 0., 0.
        reference = rho0
    else:
        profile, inflow = sonic_flow(rin, rout, vc, sonic, cooling)
        reference = density_reference(profile, rin, rout)

    x, rc, focus = grid(n, rin, rsrc, rout, profile, cooling, inflow_cells, fixed, off,
                        precursor_cells=precursor_cells)
    # Subdivide the actual source cells and rebuild their injection rates.
    # Keep the launch limit so a restarted contact is still free to retreat.
    launch_radius = x[n//2]
    if _refinement is not None:
        x = jnp.asarray(_refinement.edges)
    r = np.asarray(centers(x))
    q = profile(r) if profile else np.tile([rho0, 0., p0], (n, 1))
    boundary = reservoir(profile, x, q, vc, inflow, cooling, stationary=off) if profile else None
    if perturb is not None:
        q = perturb(r, q.copy())

    gravity = (vc, rout)
    state, src = initial_state(x, q, gravity, rsrc, mdot, pdot, power)
    if moving_budgets:
        start = int(jnp.count_nonzero(src[:, 0]))
        state = state._replace(moving=budgets.initial(x, state.U, start, gravity, cooling, reference))
    if face_budgets:
        state = state._replace(budgets=jnp.zeros((1 if off else 2, 4)))
    motion = stationary if off or fixed else redistribute(
        x, rsrc, cooling, transport, reference, field_cells, cooling_cells, focus,
        precursor_cells=precursor_cells, launch_radius=launch_radius)
    width = n//2 if field_cells else n//3
    vmax = 0. if off else np.sqrt(2*power/mdot)
    observe = None
    if parcel_edges is not None:
        initial, observe = tracker(parcel_edges, state, rsrc, gravity, cooling)
        state = state._replace(track=initial)
    if _refinement is not None:
        state = _refinement.restore(state, gravity, observe)
    if clouds is None:
        step = timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl, reference, width, observe,
                           subcycle_enabled=subcycle_enabled, thermal_limit=thermal_limit)
    else:
        state = multiphase.initial(state, gravity, clouds, cold_profile)
        step = multiphase.timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl,
                                      rsrc, clouds, thermal_limit)
    # Round away the last digits, so that a longer run passes through the same output times.
    times = np.array([float(f"{t:.12g}") for t in np.linspace(float(state.t), end, frames+1)])
    times[0] = float(state.t)
    if not np.all(np.diff(times) > 0):
        raise ValueError("Need increasing output times after the restart")
    snapshots, samples, crossings = [], [], []
    for state, seconds in integrate(times, state, step, history, crossings, checkpoint, checkpoint_minutes,
                                    parent=_refinement):
        if progress is not None:
            progress(float(state.t), int(state.steps), seconds)
        q = np.asarray(primitives(jnp.asarray(state.U), state.x, gravity))
        snapshot = dict(edges=state.x, q=q, U=state.U, shell_radiated=state.rad,
                        outward=state.out, force=state.force, steps=state.steps,
                        substeps=state.substeps, retries=state.retries,
                        contact=tracer_contact(state.x, q[:, 3]), advance_seconds=seconds)
        if face_budgets:
            snapshot["inner_flux"] = state.budgets[0]
            if not off:
                snapshot["launch_flux"] = state.budgets[1]
        if moving_budgets:
            snapshot.update(budgets.snapshot(state.moving, state.x, state.U, vc, rout))
        if clouds is not None:
            snapshot.update(multiphase.snapshot(state, q, clouds))
        snapshots.append(snapshot)
        if observe:
            samples.append({k: state.track[k] for k in ("r", "T", "rho", "sources", "sink", "front", "persistent")})
    result = snapshot_data(times, snapshots, src, cfl, seconds, state.peaks)
    if clouds is not None:
        multiphase.budgets(result, clouds)
    result.update(thermal_limit=thermal_limit, subcycle_enabled=subcycle_enabled)
    if _refinement is not None:
        result.update(parent_n=_refinement.origin["n"], parent_sha256=_refinement.origin["sha256"])
    if observe:
        result.update(parcel_data(parcel_edges, samples, state.track, crossings))
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.T, cooling.rate))
    return dict(fixed=off or fixed, p0=p0, diffusivity=diffusivity, spitzer=spitzer, saturation=saturation,
                field_cells=field_cells, cooling_cells=cooling_cells, inflow_cells=inflow_cells,
                precursor_cells=precursor_cells,
                inflow_cut=np.nan if rc is None else rc,
                inflow=inflow, sonic=np.nan if sonic is None else sonic, rho0=rho0, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


def integrate(times, state, step, history, crossings, checkpoint, minutes, *, parent=None):
    """Run compiled batches between snapshots. Only the accepted prefix is durable."""
    @jax.jit
    def advance(state, stop, rows):
        def more(carry):
            s, _, used = carry
            running = (s.t < stop) & (s.fraction > 2.**-24) & (used < BATCH)
            if s.track is not None:
                running &= ~jnp.any(s.track["crossing"])
            return running

        return jax.lax.while_loop(more, lambda c: step(c[0], stop, c[1], c[2]), (state, rows, 0))

    seconds, writing = 0., None
    with ExitStack() as files:  # Close the history and free the lock however the run ends.
        stream = None if history is None else files.enter_context(history_file(history))
        # Reserve room to finish the final group of fine steps in a batch.
        rows = None if stream is None else jnp.empty((BATCH+64, len(COLUMNS.split())))
        for i, stop in enumerate(times):
            drained = len(crossings)
            if checkpoint is not None and writing is None:
                saved = load(checkpoint, i, stop, state)
                if saved is not None:
                    state, seconds, events, finished = saved
                    crossings.append(events)
                    if finished:
                        yield state, seconds
                        continue
                writing = files.enter_context(lock(checkpoint))
                if i == 0 and parent is not None and state.track is not None:
                    # Store all prior crossings in the first child checkpoint, once.
                    crossings.extend(parent.crossings())
                if i:
                    advance(state, state.t, rows)  # Compile before the clock starts.
            start = perf_counter()
            while True:
                if perf_counter()-start > 60*minutes:  # Nothing has been saved since start.
                    seconds += perf_counter()-start
                    save(checkpoint, i, stop, jax.device_get(state), seconds, crossings[drained:])
                    start = perf_counter()
                updated, rows, used = advance(state, stop, rows)
                used = int(used)
                if stream is not None:
                    if used > len(rows):
                        # Replay from the last committed state if a group exceeded the reserve.
                        rows = jnp.empty((used, rows.shape[1]))
                        continue
                    stream.write(np.asarray(rows, dtype="<f8")[:used].tobytes())
                    stream.flush()
                state = updated
                if state.track is not None:
                    # Drain sparse parcel events without changing the target
                    # time or shortening the next hydrodynamic step.
                    direction = np.asarray(state.track["crossing"])
                    ids = np.flatnonzero(direction)
                    if len(ids):
                        crossings.append(np.column_stack((np.full(len(ids), float(state.t)), ids, direction[ids])))
                        state.track["crossing"] = jnp.zeros_like(state.track["crossing"])
                        continue
                if used < BATCH:
                    break
            host = jax.device_get(state)
            if i:
                seconds += perf_counter()-start
            if host.t != stop:
                if hasattr(host, "C"):
                    raise FloatingPointError(
                        f"Could not find a physical coupled step at t={host.t:.9g}. "
                        "Check thermal limits and cloud rates. Gross mass and count rates must "
                        "be finite and nonnegative, and drag must damp the slip.")
                raise FloatingPointError(f"Could not find a physical step satisfying thermal limits at t={host.t:.9g}")
            if checkpoint is not None:
                save(checkpoint, i, stop, host, seconds, crossings[drained:])
            yield host, seconds


def snapshot_data(times, rows, src, cfl, seconds, peaks):
    """Assemble snapshots and integrate the source and boundary budgets once."""
    data = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    total = data["U"].sum(axis=1)
    radiated = data["shell_radiated"].sum(axis=1)
    injected = (times-times[0])[:, None]*np.asarray(src).sum(0)
    net = total-total[0]-injected+(data["outward"]-data["outward"][0])
    net[:, 1] -= data["force"]-data["force"][0]
    net[:, 2] += radiated-radiated[0]
    return dict(**data, t=times, seconds=seconds, cfl=cfl, thermal_peak=peaks, radiated=radiated, residual=net)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--mdot", type=float, help="Mass injected per unit time")
    parser.add_argument("--pdot", type=float, help="Outward radial momentum injected per unit time")
    parser.add_argument("--power", type=float, help="Injected kinetic plus thermal power")
    parser.add_argument("--sonic", type=float, help="Sonic radius of the steady cooling flow")
    parser.add_argument("--no-wind", action="store_true", help="Turn off injection and hold the grid fixed")
    for key in ("vc", "rho0", "p0", "rin", "rsrc", "rout"):
        parser.add_argument("--"+key, type=float)
    common_options(parser)
    parser.add_argument("--amplitude", type=float, default=3., help="Power law normalization, zero disables cooling")
    parser.add_argument("--exponent", type=float, default=0.)
    parser.add_argument("--cutoff", type=float, default=.0025)
    parser.add_argument("--table", type=Path, help="Two whitespace-separated columns T and Lambda")
    args = vars(parser.parse_args())
    table = args.pop("table", None)
    amp, index, cutoff = args.pop("amplitude"), args.pop("exponent"), args.pop("cutoff")
    cooling = Cooling(*np.loadtxt(table, unpack=True)) if table else (
        None if amp == 0 else Cooling.power_law(amp, index, cutoff))
    if args.pop("no_wind", False):
        args.update(mdot=0., pdot=0., power=0.)
    args["cooling"] = cooling
    path, result = run_and_save(parser, simulate, args, table=table)
    print(path, "steps", result["steps"][-1], "substeps", result["substeps"][-1],
          "seconds", result["seconds"], "radiated", result["radiated"][-1],
          "peak cooling and conduction changes", result["thermal_peak"],
          "max budget errors", abs(result["residual"]).max(0))
