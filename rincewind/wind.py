"""A continuously driven spherical wind bubble on a moving mesh."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .advance import THERMAL_LIMIT, State, timestepper
from .history import BATCH, COLUMNS, history_file
from .inflow import reservoir, sonic_flow
from .mesh import grid, redistribute, stationary, tracer_contact
from .parcels import parcel_data, tracker
from .physics import GAMMA, Cooling, Transport, potential
from .radial import centers, primitives, volumes
from .riemann import conserved


def contact_law(power, density_scale, omega):
    """Energy-driven thin-shell estimate R = C t^eta in rho = K r^-omega."""
    eta = 3 / (5 - omega)
    c = (3 - omega)*power / (2*np.pi*density_scale*eta*((4-omega)*eta-1)*(1+2*eta))
    return c**(1/(5-omega)), eta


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
    state = State(0., x, U, jnp.zeros(n), jnp.zeros(4), 0., 0, 0, 0,
                  jnp.zeros(2), jnp.full(n, jnp.inf), 1.)
    if not mdot:
        return state, jnp.zeros_like(U)

    # Uniform volume injection. Each unit of new mass also carries local Phi.
    weight = jnp.where(r < rsrc, volume, 0.)
    rates = weight[:, None]/weight.sum()*jnp.array([mdot, pdot, power, mdot])
    return state, rates.at[:, 2].add(rates[:, 0]*phi)


def simulate(mdot=.01, pdot=.14, power=1., *, fixed=False, sonic=None, vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             diffusivity=0., spitzer=0., saturation=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35, history=None,
             field_cells=0., cooling_cells=16., inflow_cells=0., perturb=None, parcel_edges=None,
             face_budgets=False, subcycle_enabled=True, thermal_limit=THERMAL_LIMIT, progress=None):
    """Return snapshots and integrated source, boundary, force and cooling budgets.

    Use rho0 and p0 for static gas, or sonic for a gravitational cooling flow.
    Set all injection rates to zero for a wind-off control. Optional perturb(r, q)
    returns perturbed (rho, radial velocity, pressure) after building the steady state.
    Optional parcel_edges are bins in cumulative ambient mass, in code units.
    face_budgets records cumulative fluxes toward increasing radius at the sink,
    outer boundary and (when powered) the source edge. progress(t, steps, seconds)
    runs on the host at each output, including the initial state after compilation.
    """
    off = mdot == pdot == power == 0
    if not (np.isfinite([mdot, pdot, power]).all()
            and (off or (mdot > 0 and power > 0 and 0 <= pdot <= np.sqrt(2*mdot*power)))):
        raise ValueError("Use all-zero injection or positive wind mass and energy with 0 <= pdot <= sqrt(2 mdot power)")
    if not (0 < rin < rsrc < rout < np.inf and 0 < cfl <= .5 and 0 < end < np.inf
            and isinstance(n, (int, np.integer)) and n >= 16 and isinstance(frames, (int, np.integer)) and frames >= 1
            and 0 < rho0 < np.inf and 0 < p0 < np.inf):
        raise ValueError("Check radii, atmosphere, resolution, end time and CFL")
    if not callable(conductivity) and not 0 <= conductivity < np.inf:
        raise ValueError("Conductivity must be nonnegative and finite")
    if not (0 <= field_cells < np.inf and 0 < cooling_cells < np.inf):
        raise ValueError("Use nonnegative field_cells and positive cooling_cells")
    if not all(0 <= value < np.inf for value in (diffusivity, spitzer, saturation)):
        raise ValueError("Use nonnegative finite diffusivity, Spitzer coefficient and saturation parameter")
    if not 0 < thermal_limit <= THERMAL_LIMIT:
        raise ValueError(f"Require 0 < thermal_limit <= {THERMAL_LIMIT}")
    if saturation and not spitzer:
        raise ValueError("Saturation applies only to positive Spitzer conductivity")
    transport = None
    if conductivity or diffusivity or spitzer:
        transport = Transport(conductivity, diffusivity, spitzer, saturation)
    if fixed and field_cells:
        raise ValueError("A stationary grid cannot track the Field length")
    if field_cells and (cooling is None or transport is None):
        raise ValueError("On-the-fly refinement needs cooling and conduction")
    if not 0 <= inflow_cells < np.inf or (inflow_cells and sonic is None):
        raise ValueError("inflow_cells requires a cooling flow and a nonnegative finite target")

    if sonic is None:
        profile, inflow, vc = None, 0., 0.
        reference, density_scale, omega = rho0, rho0, 0.
    else:
        profile, density_scale, inflow = sonic_flow(rin, rout, vc, sonic, cooling)
        reference, omega = density_reference(profile, rin, rout), 1.5

    x, rc, focus = grid(n, rin, rsrc, rout, profile, cooling, inflow_cells, fixed, off)
    r = np.asarray(centers(x))
    q = profile(r) if profile else np.tile([rho0, 0., p0], (n, 1))
    boundary = reservoir(profile, x, q, vc, inflow, cooling, stationary=off) if profile else None
    if perturb is not None:
        q = perturb(r, q.copy())

    gravity = (vc, rout)
    state, src = initial_state(x, q, gravity, rsrc, mdot, pdot, power)
    if face_budgets:
        state = state._replace(budgets=jnp.zeros((1 if off else 2, 4)))
    motion = stationary if off or fixed else redistribute(
        x, rsrc, cooling, transport, reference, field_cells, cooling_cells, focus)
    width = n//2 if field_cells else n//3
    vmax = 0. if off else np.sqrt(2*power/mdot)
    observe = None
    if parcel_edges is not None:
        initial, observe = tracker(parcel_edges, state, rsrc, gravity, cooling)
        state = state._replace(track=initial)
    step = timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl, reference, width, observe,
                       subcycle_enabled=subcycle_enabled, thermal_limit=thermal_limit)
    times = np.linspace(0., end, frames+1)
    snapshots, samples, crossings = [], [], []
    budgets, advance_times = [], []
    for state, seconds in integrate(times, state, step, history, crossings):
        _, edges, U, rad, out, force, steps, fine, retries, peaks, *_ = state
        if face_budgets:
            budgets.append(state.budgets)
        advance_times.append(seconds)
        if progress is not None:
            progress(float(state.t), int(steps), seconds)
        q = np.asarray(primitives(jnp.asarray(U), edges, gravity))
        snapshots.append((edges, q, U, rad, out, force, steps, fine, retries, tracer_contact(edges, q[:, 3])))
        if observe:
            samples.append({k: state.track[k] for k in ("r", "T", "rho", "sources", "sink", "front", "persistent")})
    result = snapshot_data(times, snapshots, src, cfl, seconds, peaks)
    result.update(thermal_limit=thermal_limit, subcycle_enabled=subcycle_enabled,
                  advance_seconds=np.asarray(advance_times))
    if face_budgets:
        inner = np.asarray(budgets)[:, 0]
        result.update(inner_flux=inner, outer_flux=result["outward"]+inner)
        if not off:
            result.update(launch_flux=np.asarray(budgets)[:, 1])
    if observe:
        result.update(parcel_data(parcel_edges, samples, state.track, crossings))
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.t, cooling.rate))
    coeff, eta = contact_law(power, density_scale, omega)
    return dict(fixed=off or fixed, p0=p0, diffusivity=diffusivity, spitzer=spitzer, saturation=saturation,
                field_cells=field_cells, cooling_cells=cooling_cells, inflow_cells=inflow_cells,
                inflow_cut=np.nan if rc is None else rc, analytic=coeff*times**eta,
                inflow=inflow, sonic=np.nan if sonic is None else sonic, rho0=rho0, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


def integrate(times, state, step, history, crossings):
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

    seconds = 0.
    with (history_file(history) if history is not None else nullcontext()) as stream:
        # Reserve room to finish the final group of fine steps in a batch.
        rows = None if stream is None else jnp.empty((BATCH+64, len(COLUMNS.split())))
        for i, stop in enumerate(times):
            start = perf_counter()
            while True:
                updated, rows, used = advance(state, stop, rows)
                if stream is not None:
                    used = int(used)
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
                if stream is None or used < BATCH:
                    break
            host = jax.device_get(state)
            if i:
                seconds += perf_counter()-start
            if host.t != stop:
                raise FloatingPointError(f"Could not find a physical step satisfying thermal limits at t={host.t:.9g}")
            yield host, seconds


def snapshot_data(times, rows, src, cfl, seconds, peaks):
    """Assemble snapshots and integrate the source and boundary budgets once."""
    keys = ("edges", "q", "U", "shell_radiated", "outward", "force", "steps", "substeps", "retries", "contact")
    data = dict(zip(keys, map(np.asarray, zip(*rows))))
    total = data["U"].sum(axis=1)
    radiated = data["shell_radiated"].sum(axis=1)
    injected = times[:, None]*np.asarray(src).sum(0)
    net = total-total[0]-injected+data["outward"]
    net[:, 1] -= data["force"]
    net[:, 2] += radiated
    return dict(**data, t=times, seconds=seconds, cfl=cfl, thermal_peak=peaks, radiated=radiated, residual=net)


def numerical_options(parser):
    """Shared CLI options for the dimensional and scaled wind sources."""
    parser.add_argument("--fixed", action="store_true", help="Use a stationary reference grid")
    for key in ("end", "cfl", "conductivity"):
        parser.add_argument("--"+key, type=float)
    parser.add_argument("--diffusivity", type=float, help="El-Badry D in kappa_mix = rho D")
    parser.add_argument("--spitzer", type=float, help="Coefficient of T^(5/2) in code units")
    parser.add_argument("--saturation", type=float, nargs="?", const=.3,
                        help="Limit only Spitzer heat flux to 5 phi rho T^(3/2), optional phi (default 0.3)")
    parser.add_argument("--inflow-cells", type=float, help="Target cells per inflow cooling length at the cutoff")
    parser.add_argument("--field-cells", type=float, help="Redistribute faces during launch for this many cells per cold-edge Field length (off by default)")
    parser.add_argument("--cooling-cells", type=float,
                        help="Cells per local cooling length through the shocked layer with --field-cells (default 16)")
    parser.add_argument("--n", type=int, help="Number of spherical shells")
    parser.add_argument("--frames", type=int, help="Number of output intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--mdot", type=float, help="Mass injected per unit time")
    parser.add_argument("--pdot", type=float, help="Outward radial momentum injected per unit time")
    parser.add_argument("--power", type=float, help="Injected kinetic plus thermal power")
    parser.add_argument("--sonic", type=float, help="Sonic radius of the steady cooling flow")
    parser.add_argument("--no-wind", action="store_true", help="Turn off injection and hold the grid fixed")
    for key in ("vc", "rho0", "p0", "rin", "rsrc", "rout"):
        parser.add_argument("--"+key, type=float)
    numerical_options(parser)
    parser.add_argument("--amplitude", type=float, default=3., help="Power law normalization, zero disables cooling")
    parser.add_argument("--exponent", type=float, default=0.)
    parser.add_argument("--cutoff", type=float, default=.0025)
    parser.add_argument("--table", type=Path, help="Two whitespace-separated columns T and Lambda")
    parser.add_argument("--out", type=Path, default=Path("output/wind.npz"))
    args = vars(parser.parse_args())
    path, table = args.pop("out"), args.pop("table", None)
    if path.suffix != ".npz":
        path = Path(str(path)+".npz")
    history = path.with_suffix(".hst")
    if table and table.resolve() in (path.resolve(), history.resolve()):
        parser.error("Choose an output name that preserves the cooling table")
    amp, index, cutoff = args.pop("amplitude"), args.pop("exponent"), args.pop("cutoff")
    cooling = Cooling(*np.loadtxt(table, unpack=True)) if table else (
        None if amp == 0 else Cooling.power_law(amp, index, cutoff))
    if args.pop("no_wind", False):
        args.update(mdot=0., pdot=0., power=0.)
    result = simulate(**args, cooling=cooling, history=history)
    np.savez_compressed(path, **result)
    print(path, "steps", result["steps"][-1], "substeps", result["substeps"][-1],
          "seconds", result["seconds"], "radiated", result["radiated"][-1],
          "peak cooling and conduction changes", result["thermal_peak"],
          "max budget errors", abs(result["residual"]).max(0))
