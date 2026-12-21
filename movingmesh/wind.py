"""A continuously driven spherical wind bubble on a moving mesh."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .advance import State, timestepper
from .history import BATCH, COLUMNS, history_file, tracer_contact
from .inflow import reservoir, sonic_flow
from .mesh import inflow_focus, mesh, redistribute
from .physics import GAMMA, Cooling, Transport, cooling_flow, potential
from .radial import centers, primitives, volumes
from .riemann import conserved


def contact_law(power, density_scale, omega):
    """Energy-driven thin-shell estimate R = C t^eta in rho = K r^-omega."""
    eta = 3 / (5 - omega)
    c = (3 - omega)*power / (2*np.pi*density_scale*eta*((4-omega)*eta-1)*(1+2*eta))
    return c**(1/(5-omega)), eta


def simulate(mdot=.01, pdot=.14, power=1., *, inflow=0., sonic=None, vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             diffusivity=0., spitzer=0., saturation=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35, history=None,
             field_cells=0., cooling_cells=16., inflow_cells=0., perturb=None):
    """Return snapshots and integrated source, boundary, force and cooling budgets.

    Set all injection rates to zero for a wind-off control. Optional perturb(r, q)
    returns perturbed (rho, radial velocity, pressure) after building the steady state.
    """
    off = mdot == pdot == power == 0
    if sonic is not None and inflow:
        raise ValueError("Specify either a sonic radius or a subsonic inflow rate")
    if not (np.isfinite([mdot, pdot, power, inflow, vc, rho0, p0, rin, rsrc, rout, end, cfl]).all()
            and (off or (mdot > 0 and power > 0 and 0 <= pdot <= np.sqrt(2*mdot*power)))):
        raise ValueError("Use all-zero injection or positive wind mass and energy with 0 <= pdot <= sqrt(2 mdot power)")
    if not (0 < rin < rsrc < rout and 0 < cfl <= .5 and end > 0
            and isinstance(n, (int, np.integer)) and n >= 16 and isinstance(frames, (int, np.integer)) and frames >= 1
            and inflow >= 0 and rho0 > 0 and p0 > 0):
        raise ValueError("Check radii, atmosphere, resolution, end time and CFL")
    if not callable(conductivity) and not 0 <= conductivity < np.inf:
        raise ValueError("Conductivity must be nonnegative and finite")
    if not (0 <= field_cells < np.inf and 0 < cooling_cells < np.inf):
        raise ValueError("Use nonnegative field_cells and positive cooling_cells")
    if not all(0 <= value < np.inf for value in (diffusivity, spitzer, saturation)):
        raise ValueError("Use nonnegative finite diffusivity, Spitzer coefficient and saturation parameter")
    if saturation and not spitzer:
        raise ValueError("Saturation applies only to positive Spitzer conductivity")
    transport = None
    if conductivity or diffusivity or spitzer:
        transport = Transport(conductivity, diffusivity, spitzer, saturation)
    if field_cells and (cooling is None or transport is None):
        raise ValueError("On-the-fly refinement needs cooling and conduction")
    if not 0 <= inflow_cells < np.inf or (inflow_cells and sonic is None and not inflow):
        raise ValueError("inflow_cells requires a cooling flow and a nonnegative finite target")
    if sonic is not None:
        ambient, density_scale, inflow = sonic_flow(rin, rout, vc, sonic, cooling)
    elif inflow:
        ambient, density_scale = cooling_flow(rin, rout, vc, inflow, cooling)
    if inflow:
        # Compare shocked gas with the initial flow at its current radius.
        density = jnp.asarray(ambient(np.geomspace(rin, rout, 1025))[:, 0])

        def reference(r):
            u = jnp.log(r/rin)*(len(density)-1)/np.log(rout/rin)
            j = jnp.clip(u.astype(int), 0, len(density)-2)
            return density[j] + (u-j)*(density[j+1]-density[j])
        omega = 1.5
    else:
        vc, density_scale, omega = 0., rho0, 0.
        reference = rho0
    coeff, eta = contact_law(power, density_scale, omega)
    if coeff*end**eta >= rout:
        raise ValueError("Analytic contact leaves the grid. Increase rout or reduce end")

    # The early similarity solution starts at zero with infinite speed.
    guard = rsrc + min(rsrc, .1*(rout-rsrc))
    focus = rc = None
    if inflow_cells:
        rc, focus = inflow_focus(ambient, rin, rout, cooling, inflow_cells)
        if rc is not None and rc > rsrc:
            guard = min(guard, .5*(rsrc+rc))
    # Borrow from the free wind if the transition is inside the fixed source.
    # Coarsening the supersonic sink here can exhaust its internal energy.
    extra = n//8 if rc is not None and rc <= rsrc and not off else 0

    def graded(radius):
        return mesh(n, rin, rsrc, rout, radius, sonic=sonic is not None, source_extra=extra)

    base = jnp.geomspace(rin, rout, n+1) if off else graded(guard)
    x0 = base
    if focus is not None:
        if off:
            x0 = focus(base)
        elif rc <= rsrc:
            ns = int(jnp.count_nonzero(base < rsrc))
            x0 = base.at[:ns+1].set(focus(base[:ns+1], fraction_limit=extra/ns))
            focus = None
        else:
            x0 = focus(base, n//2)
    r = centers(x0)
    q0 = ambient(np.asarray(r)) if inflow else np.tile([rho0, 0., p0], (n, 1))
    boundary = None
    if inflow:
        # Preserve the reflecting source of the original rate-selected wind example.
        boundary = reservoir(ambient, x0, q0, vc, inflow, cooling,
                             stationary=off, absorb=off or sonic is not None)
    if perturb is not None:
        q0 = perturb(np.asarray(r), q0.copy())
    phi = potential(r, vc, rout)
    gas = conserved(jnp.asarray(q0), GAMMA)
    gas = gas.at[:, 2].add(gas[:, 0]*phi)
    U0 = volumes(x0)[:, None]*jnp.column_stack((gas, jnp.zeros(n)))
    start = (guard/coeff)**(1/eta) if not off else np.inf

    def analytic(t):
        speed = jnp.where(t < start, 0., eta*coeff*jnp.maximum(t, start)**(eta-1))
        return jnp.maximum(guard, coeff*t**eta), speed

    if off:
        def motion(t, x, q):
            return jnp.zeros_like(x), jnp.inf, lambda dt: x
    elif field_cells:
        motion = redistribute(x0, rsrc, analytic, cooling, transport, reference, field_cells, cooling_cells, focus)
    else:
        shape = (graded(rout)-base)/(rout-guard)

        initial = x0 if focus is None else base

        def target(radius):
            edges = initial + shape*(radius-guard)
            return edges if focus is None else focus(edges, n//2)

        def motion(t, x, q):
            def move(dt):
                return target(analytic(t+dt)[0])
            radius, speed = analytic(t)
            # Differentiate the regraded trajectory for the relative-velocity CFL.
            w = shape*speed if focus is None else jax.jvp(target, (radius,), (speed,))[1]
            return w, jnp.where(t < start, start-t, jnp.inf), move

    times = np.linspace(0., end, frames+1)
    # Redistribution brings more of the mesh into the subcycled shell.
    width = n//2 if field_cells else n//3
    if off:
        src, vmax = jnp.zeros_like(U0), 0.
    else:
        weight = jnp.where(r < rsrc, volumes(x0), 0.)
        src = weight[:, None]/weight.sum() * jnp.array([mdot, pdot, power, mdot])
        src = src.at[:, 2].add(src[:, 0]*phi)
        vmax = np.sqrt(2*power/mdot)
    gravity = (vc, rout)
    step = timestepper(motion, src, vmax, gravity, boundary, cooling, transport, cfl, reference, width)
    state = State(0., x0, U0, jnp.zeros(n), jnp.zeros(4), 0., 0, 0, 0,
                  jnp.zeros(2), jnp.full(n, jnp.inf), 1.)
    snapshots = []
    for state, seconds in integrate(times, state, step, history):
        _, edges, U, rad, out, force, steps, fine, retries, peaks, *_ = state
        q = np.asarray(primitives(jnp.asarray(U), edges, gravity))
        snapshots.append((edges, q, U, rad, out, force, steps, fine, retries, tracer_contact(edges, q[:, 3])))
    result = snapshot_data(times, snapshots, src, cfl, seconds, peaks)
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.t, cooling.rate))
    return dict(diffusivity=diffusivity, spitzer=spitzer, saturation=saturation,
                field_cells=field_cells, cooling_cells=cooling_cells, inflow_cells=inflow_cells,
                inflow_cut=np.nan if rc is None else rc, analytic=coeff*times**eta,
                inflow=inflow, sonic=np.nan if sonic is None else sonic, rho0=rho0, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


def integrate(times, state, step, history):
    """Run compiled batches between snapshots. Only the accepted prefix is durable."""
    @jax.jit
    def advance(state, stop, rows):
        def more(carry):
            s, _, used = carry
            return (s.t < stop) & (s.fraction > 2.**-24) & (used < BATCH)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--mdot", type=float, help="Mass injected per unit time")
    parser.add_argument("--pdot", type=float, help="Outward radial momentum injected per unit time")
    parser.add_argument("--power", type=float, help="Injected kinetic plus thermal power")
    parser.add_argument("--inflow", type=float, help="Inward mass rate, zero for uniform gas")
    parser.add_argument("--sonic", type=float, help="Sonic radius of the steady cooling flow")
    parser.add_argument("--no-wind", action="store_true", help="Turn off injection and hold the grid fixed")
    for key in ("vc", "rho0", "p0", "rin", "rsrc", "rout", "end", "cfl", "conductivity"):
        parser.add_argument("--"+key, type=float)
    parser.add_argument("--diffusivity", type=float, help="Constant D in kappa_mix = rho cp D")
    parser.add_argument("--spitzer", type=float, help="Coefficient of T^(5/2) in code units")
    parser.add_argument("--saturation", type=float, nargs="?", const=.3,
                        help="Limit only Spitzer heat flux to 5 phi rho T^(3/2), optional phi (default 0.3)")
    parser.add_argument("--inflow-cells", type=float, help="Target cells per inflow cooling length at the cutoff")
    parser.add_argument("--field-cells", type=float, help="Redistribute faces during launch for this many cells per cold-edge Field length (off by default)")
    parser.add_argument("--cooling-cells", type=float,
                        help="Cells per local cooling length through the shocked layer with --field-cells (default 16)")
    parser.add_argument("--n", type=int, help="Number of spherical shells")
    parser.add_argument("--frames", type=int, help="Number of output intervals")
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
