"""A continuously driven radial wind bubble on a moving mesh."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from . import budgets, stirred
from .advance import THERMAL_LIMIT, State, timestepper
from .cascade import Cascade
from .checkpoint import check_clouds, load, lock, save
from .cli import common_options, run_and_save
from .feedback import Wake
from .geometry import Flared, Fluted, Tabulated, add_options, describe, parse_options
from .history import BATCH, COLUMNS, history_file
from .inflow import reservoir, sonic_flow
from .mesh import grid, redistribute, stationary, tracer_contact
from .parcels import parcel_data, tracker
from .physics import GAMMA, Cooling, Transport, potential
from .radial import centers, primitives, volumes
from .riemann import conserved
from .turbulence import initial as turbulent_initial, model_for, snapshot as turbulent_snapshot


def density_reference(profile, rin, rout):
    """Tabulate undisturbed inflow density for comparison on the moving grid."""
    density = jnp.asarray(profile(np.geomspace(rin, rout, 1025))[:, 0])

    def reference(r):
        u = jnp.log(r/rin)*(len(density)-1)/np.log(rout/rin)
        j = jnp.clip(u.astype(int), 0, len(density)-2)
        return density[j] + (u-j)*(density[j+1]-density[j])

    return reference


def initial_state(x, q, gravity, rsrc, mdot, pdot, power, *, geometry=None):
    """Shell integrals of mass, momentum, total energy and wind mass."""
    n = len(q)
    volume = volumes(x, geometry)
    r = centers(x, geometry)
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
             diffusivity=0., spitzer=0., saturation=0., turbulence=None,
             rin=.01, rsrc=.04, rout=3., geometry=None, n=256, end=1., frames=50, cfl=.35, history=None,
             field_cells=0., cooling_cells=16., inflow_cells=0., precursor_cells=0, shell_cells=0.,
             outer_contact=False, inner_contact=False, material_shell=False,
             perturb=None, parcel_edges=None,
             face_budgets=False, moving_budgets=False, subcycle_enabled=True, thermal_limit=THERMAL_LIMIT, progress=None,
             checkpoint=None, checkpoint_minutes=np.inf, _refinement=None,
             clouds=None, cold_profile=None, wake=None, confinement=False):
    """Return snapshots and integrated source, boundary, force and cooling budgets.

    By default the cells are spherical. A Flared, Fluted or Tabulated geometry
    prescribes a stationary tube. Injection rates are totals within the tube.
    Use rho0 and p0 for static gas, or sonic for a gravitational cooling flow.
    Set all injection rates to zero for a wind-off control. Optional perturb(r, q)
    returns perturbed (rho, radial velocity, pressure) after building the steady state.
    turbulence=True or a turbulence.Turbulence configuration replaces constant
    diffusivity by a shock-confined, evolved mixing model on one clock.
    turbulence=cascade.Cascade(...) reserves part of the non-directed input
    power for an isotropic turbulent reservoir with pressure and dissipation.
    With clouds, wake=feedback.Wake(...) also stirs eddies using slip losses.
    Use Cascade(separate_wakes=True) to evolve both eddy populations and
    report their energies and lengths separately.
    Set confinement=True to include turbulent pressure in cloud densities.
    Optional shell_cells targets the estimated cold shell thickness near the
    moving tracer without requiring an independent conductivity.
    outer_contact=True additionally follows a detached material interface
    at the outer cold edge using a fitted mesh velocity.
    Add inner_contact=True to test both contacts and update each selected
    face velocity at both hydro stages.
    Use material_shell=True alone to move a layer of gas from the tracer
    through the cooling density peak before the cold shell forms.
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
        if parcel_edges is not None or history is not None:
            raise ValueError("clouds cannot use parcel tracking or step history")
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
    if isinstance(turbulence, dict):  # A serialized Cascade from a checkpoint.
        turbulence = Cascade(**turbulence)
    cascade = isinstance(turbulence, Cascade)
    model = turbulence if cascade else model_for(turbulence)
    if cascade and (parcel_edges is not None or history is not None):
        raise ValueError("Cascade does not support parcel or step histories")
    if isinstance(wake, dict):
        wake = Wake(**wake)
    if wake is not None and (not isinstance(wake, Wake) or not cascade or clouds is None):
        raise ValueError("Use wake=Wake(...) together with clouds and turbulence=Cascade(...)")
    if not isinstance(confinement, (bool, np.bool_)) or (confinement and (not cascade or clouds is None)):
        raise ValueError("Use confinement=True together with clouds and turbulence=Cascade(...)")
    if not 0 <= shell_cells <= n//2:
        raise ValueError("Use shell_cells between zero and n//2")
    if shell_cells and (off or fixed or cooling is None or model is None or field_cells):
        raise ValueError("shell_cells needs a powered moving wind with cooling, turbulence and field_cells=0")
    if not isinstance(outer_contact, (bool, np.bool_)):
        raise ValueError("outer_contact must be a boolean")
    if not isinstance(inner_contact, (bool, np.bool_)):
        raise ValueError("inner_contact must be a boolean")
    if inner_contact and (geometry is not None or clouds is not None):
        raise ValueError("inner_contact requires a spherical single-phase wind")
    if inner_contact and not outer_contact:
        raise ValueError("inner_contact requires outer_contact")
    if not isinstance(material_shell, (bool, np.bool_)):
        raise ValueError("material_shell must be a boolean")
    if material_shell and (geometry is not None or clouds is not None):
        raise ValueError("material_shell requires a spherical single-phase wind")
    if material_shell and (outer_contact or shell_cells < 4 or inflow_cells or transport is not None):
        raise ValueError("material_shell needs shell_cells >= 4, no contact fits, inflow refinement or conduction")
    if outer_contact and (shell_cells < 4 or inflow_cells or transport is not None):
        raise ValueError("outer_contact needs shell_cells >= 4, no inflow refinement and no separate conduction")
    if model is not None:
        if diffusivity or precursor_cells:
            raise ValueError("Turbulence replaces diffusivity and cannot use precursor_cells")
        if field_cells and transport is None:
            raise ValueError("With turbulence, field_cells requires an independent conductivity or Spitzer term")
        subcycle_enabled = False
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

    if geometry is not None:
        if not isinstance(geometry, (Flared, Fluted, Tabulated)) or geometry.R != rsrc:
            raise ValueError("Use a Flared, Fluted or Tabulated geometry with R equal to rsrc")
    tube = {} if geometry is None else dict(geometry=geometry)
    if sonic is None:
        profile, inflow, vc = None, 0., 0.
        reference = rho0
    else:
        profile, inflow = sonic_flow(rin, rout, vc, sonic, cooling, **tube)
        reference = density_reference(profile, rin, rout)

    x, rc, focus = grid(n, rin, rsrc, rout, profile, cooling, inflow_cells, fixed, off,
                        precursor_cells=precursor_cells)
    # Subdivide the actual source cells and rebuild their injection rates.
    # Keep the launch limit so a restarted contact is still free to retreat.
    launch_radius = x[n//2]
    if _refinement is not None:
        x = jnp.asarray(_refinement.edges)
    r = np.asarray(centers(x, geometry))
    q = profile(r) if profile else np.tile([rho0, 0., p0], (n, 1))
    boundary = reservoir(profile, x, q, vc, inflow, cooling, stationary=off, **tube) if profile else None
    if perturb is not None:
        q = perturb(r, q.copy())

    gravity = (vc, rout)
    state, src = initial_state(x, q, gravity, rsrc, mdot, pdot, power, geometry=geometry)
    if cascade:
        state, src = stirred.initial(state, src, model, mdot, pdot, power, clouds)
        drive = float(src[:, 4].sum())
    elif model is not None:
        state, src = turbulent_initial(state, src, r, model)
    if moving_budgets:
        start = int(jnp.count_nonzero(src[:, 0]))
        state = state._replace(moving=budgets.initial(x, state.U[:, :4], start, gravity, cooling, reference, geometry=geometry))
    if face_budgets:
        state = state._replace(budgets=jnp.zeros((1 if off else 2, 4)))
    motion = stationary if off or fixed else redistribute(
        x, rsrc, cooling, transport, reference, field_cells, cooling_cells, focus,
        precursor_cells=precursor_cells, launch_radius=launch_radius, shell_target=shell_cells,
        outer_contact=outer_contact, inner_contact=inner_contact, material_shell=material_shell, gravity=gravity,
        geometry=geometry)
    if outer_contact or material_shell:
        @jax.jit
        def fitted_face(t, x, q, U):
            return motion(t, x, q, fitted_face=True, **stirred.shell_options(U, x, model, geometry))
    width = n//2 if field_cells else n//3
    vmax = 0. if off else np.sqrt(2*power/mdot)
    observe = None
    if parcel_edges is not None:
        initial, observe = tracker(parcel_edges, state, rsrc, gravity, cooling, geometry=geometry)
        state = state._replace(track=initial)
    if clouds is not None:
        state = multiphase.initial(state, gravity, clouds, cold_profile, geometry=geometry)
    if _refinement is not None:
        state = _refinement.restore(state, gravity, observe, **tube)
    if clouds is None:
        step = timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl, reference, width, observe,
                           subcycle_enabled=subcycle_enabled, thermal_limit=thermal_limit,
                           geometry=geometry, turbulence=model)
    else:
        step = multiphase.timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl,
                                      rsrc, clouds, thermal_limit, reference=reference,
                                      geometry=geometry, turbulence=model, wake=wake, confinement=confinement)
    # Round away the last digits, so that a longer run passes through the same output times.
    times = np.array([float(f"{t:.12g}") for t in np.linspace(float(state.t), end, frames+1)])
    times[0] = float(state.t)
    if not np.all(np.diff(times) > 0):
        raise ValueError("Need increasing output times after the restart")
    snapshots, samples, crossings = [], [], []
    for state, seconds in integrate(times, state, step, history, crossings, checkpoint, checkpoint_minutes,
                                    parent=_refinement, material_shell=material_shell):
        if progress is not None:
            progress(float(state.t), int(state.steps), seconds)
        snapshot = gas_snapshot(state, gravity, geometry, seconds)
        q = snapshot["q"]
        if material_shell:
            snapshot["material_shell_faces"] = np.asarray(fitted_face(state.t, state.x, q, state.U))
        if outer_contact:
            face = fitted_face(state.t, state.x, q, state.U)
            if inner_contact:
                inner_face, face = face
                snapshot["inner_contact_face"] = int(inner_face)
            snapshot["outer_contact_face"] = int(face)
        if cascade:
            snapshot.update(stirred.snapshot(state, q, model, drive, gravity, geometry))
        elif model is not None:
            snapshot.update(turbulent_snapshot(state, q, model, cooling, geometry))
        if clouds is not None:
            snapshot.update(multiphase.snapshot(state, q if confinement else snapshot["q"], clouds))
        snapshots.append(snapshot)
        if observe:
            samples.append({k: state.track[k] for k in ("r", "T", "rho", "sources", "sink", "front", "persistent")})
    src = src[:, :4]
    result = snapshot_data(times, snapshots, src, cfl, seconds, state.peaks)
    result.update(describe(geometry))
    if clouds is not None:
        multiphase.budgets(result, clouds)
    result.update(thermal_limit=thermal_limit, subcycle_enabled=subcycle_enabled)
    if outer_contact:
        result["outer_contact"] = True
    if inner_contact:
        result["inner_contact"] = True
    if material_shell:
        result["material_shell"] = True
    if cascade:
        balance = (result["turbulent_energy"].sum(axis=1) + result["turbulent_outward"]
                   + result["turbulent_dissipated"] + result["turbulent_dropout"] + result["turbulent_limited"]
                   - result["turbulent_injected"] - result["turbulent_wakes"] - result["turbulent_work"])
        parameters = vars(model).copy()
        if not model.separate_wakes:
            parameters.pop("separate_wakes")
        if not model.flux_memory:
            parameters.pop("flux_memory")
        result.update(turbulence_parameters=np.array(list(parameters.values())),
                      turbulence_names=np.array(list(parameters)), shell_cells=shell_cells,
                      turbulent_residual=balance-balance[0])
        if wake is not None:
            result.update({"wake_"+k: v for k, v in vars(wake).items() if v is not None})
        if confinement:
            result["cloud_confinement"] = True
    elif model is not None:
        params = model.parameters()
        result.update(turbulence_parameters=np.asarray(params), turbulence_names=np.asarray(model._fields[:len(params)]),
                      shell_cells=shell_cells)
    if _refinement is not None:
        result.update(parent_n=_refinement.origin["n"], parent_sha256=_refinement.origin["sha256"])
    if observe:
        result.update(parcel_data(parcel_edges, samples, state.track, crossings, geometry=geometry))
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.T, cooling.rate))
    return dict(fixed=off or fixed, p0=p0, diffusivity=diffusivity, spitzer=spitzer, saturation=saturation,
                field_cells=field_cells, cooling_cells=cooling_cells, inflow_cells=inflow_cells,
                precursor_cells=precursor_cells,
                inflow_cut=np.nan if rc is None else rc,
                inflow=inflow, sonic=np.nan if sonic is None else sonic, rho0=rho0, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


def _check_mesh_precision(state):
    """A CFL step can round both face displacements to the same value."""
    x = np.asarray(state.x)
    width = np.diff(x)
    spacing = np.spacing(x[1:])
    # At 1,024 spacings, rounding two radii can change the width by 0.1%.
    narrow = width <= 1024*spacing
    if np.any(narrow):
        i = int(np.argmax(narrow))
        raise FloatingPointError(
            f"The material shell mesh lost radial precision at t={float(state.t):.17g}. "
            f"Cell {i} at r={x[i]:.17g} is only {width[i]/spacing[i]:g} "
            "floating-point spacings wide. Use an earlier state or change the mesh.")


def integrate(times, state, step, history, crossings, checkpoint, minutes, *, parent=None, material_shell=False):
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
                    if material_shell:
                        _check_mesh_precision(state)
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
                if material_shell:
                    _check_mesh_precision(state)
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


def gas_snapshot(state, gravity, geometry, seconds):
    """Diffuse gas fields and cumulative fluxes on the current mesh."""
    q = np.asarray(primitives(jnp.asarray(state.U), state.x, gravity, geometry))
    gas = dict(edges=state.x, q=q, U=state.U[:, :4], shell_radiated=state.rad,
               outward=state.out[:4], force=state.force, steps=state.steps,
               substeps=state.substeps, retries=state.retries, advance_seconds=seconds,
               contact=tracer_contact(state.x, q[:, 3], geometry=geometry))
    if state.budgets is not None:
        gas["inner_flux"] = state.budgets[0]
        if len(state.budgets) == 2:  # A control has only the inner boundary.
            gas["launch_flux"] = state.budgets[1]
    if state.moving is not None:
        gas.update(budgets.snapshot(state.moving, state.x, gas["U"], *gravity, geometry=geometry))
    return gas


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
    parser.add_argument("--vc", type=float, help="Circular speed with --sonic (default 1)")
    parser.add_argument("--rho0", type=float, help="Uniform ambient density (default 1)")
    parser.add_argument("--p0", type=float, help="Uniform ambient pressure (default 0.0025)")
    parser.add_argument("--rin", type=float, help="Inner boundary radius (default 0.01)")
    parser.add_argument("--rsrc", type=float, help="Outer radius of the hot source (default 0.04)")
    parser.add_argument("--rout", type=float, help="Outer boundary radius (default 3)")
    add_options(parser)
    common_options(parser)
    loss = parser.add_argument_group("radiative cooling")
    loss.add_argument("--amplitude", type=float, default=3., help="Power law normalization, zero disables cooling")
    loss.add_argument("--exponent", type=float, default=0., help="Temperature exponent (default 0)")
    loss.add_argument("--cutoff", type=float, default=.0025, help="Lower temperature cutoff (default 0.0025)")
    loss.add_argument("--table", type=Path, help="Two columns T and Lambda, overrides the power law")
    args = vars(parser.parse_args())
    parse_options(args, args.get("rsrc", .04))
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
