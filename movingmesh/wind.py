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
from .mesh import mesh, refine_shell, redistribute
from .physics import GAMMA, Cooling, cooling_flow, potential
from .radial import centers, primitives, volumes
from .riemann import conserved


def contact_law(power, density_scale, omega):
    """Energy-driven thin-shell estimate R = C t^eta in rho = K r^-omega."""
    eta = 3 / (5 - omega)
    c = (3 - omega)*power / (2*np.pi*density_scale*eta*((4-omega)*eta-1)*(1+2*eta))
    return c**(1/(5-omega)), eta


def simulate(mdot=.01, pdot=.14, power=1., *, inflow=0., vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35, history=None, refine_from=None,
             field_cells=0., cooling_cells=16.):
    """Return snapshots and integrated source, boundary, force and cooling budgets."""
    t0 = 0.
    if refine_from is not None:
        data = refine_from
        t0 = float(data['t'][-1])
        rin, rout = data['edges'][-1, [0, -1]]
        rsrc, vc, inflow = map(float, (data['rsrc'], data['vc'], data['inflow']))
        rho0 = float(data.get('rho0', data['q'][0, -1, 0]))
        mdot, pdot, power = data['injection']
        if not len(data['cooling']):
            raise ValueError("Field length refinement needs radiative cooling")
        cooling = Cooling(*data['cooling'].T)
        if not callable(conductivity):
            if data['conductivity'] == "callable":
                raise ValueError("Pass the original conductivity function to simulate")
            conductivity = float(data['conductivity'])
    if not (np.isfinite([mdot, pdot, power, inflow, vc, rho0, p0, rin, rsrc, rout, end, cfl]).all()
            and mdot > 0 and power > 0 and 0 <= pdot <= np.sqrt(2*mdot*power)):
        raise ValueError("Use finite inputs, positive wind mass and energy, and 0 <= pdot <= sqrt(2 mdot power)")
    if not (0 < rin < rsrc < rout and 0 < cfl <= .5 and end > t0
            and isinstance(n, (int, np.integer)) and n >= 16 and isinstance(frames, (int, np.integer)) and frames >= 1
            and inflow >= 0 and rho0 > 0 and p0 > 0):
        raise ValueError("Check radii, atmosphere, resolution, end time and CFL")
    if not callable(conductivity) and not 0 <= conductivity < np.inf:
        raise ValueError("Conductivity must be nonnegative and finite")
    if not (0 <= field_cells < np.inf and 0 < cooling_cells < np.inf):
        raise ValueError("Use nonnegative field_cells and positive cooling_cells")
    if field_cells and (refine_from is not None or cooling is None or conductivity == 0):
        raise ValueError("On-the-fly refinement needs a fresh launch with cooling and conduction")
    if inflow:
        ambient, density_scale = cooling_flow(rin, rout, vc, inflow, cooling)
        reservoir = ambient(np.asarray(rout))
        # Compare shocked gas with the initial flow at its current radius.
        density = jnp.asarray(ambient(np.geomspace(rin, rout, 1025))[:, 0])

        def reference(r):
            u = jnp.log(r/rin)*(len(density)-1)/np.log(rout/rin)
            j = jnp.clip(u.astype(int), 0, len(density)-2)
            return density[j] + (u-j)*(density[j+1]-density[j])
        omega = 1.5
    else:
        vc, reservoir, density_scale, omega = 0., None, rho0, 0.
        reference = rho0
    coeff, eta = contact_law(power, density_scale, omega)
    if coeff*end**eta >= rout:
        raise ValueError("Analytic contact leaves the grid. Increase rout or reduce end")
    if refine_from is not None:
        x0, U0, motion = refine_shell(data, cooling, conductivity, reference)
    else:
        # The early similarity solution starts at zero with infinite speed.
        guard = rsrc + min(rsrc, .1*(rout-rsrc))
        x0 = mesh(n, rin, rsrc, rout, guard)
        r = centers(x0)
        q0 = ambient(np.asarray(r)) if inflow else np.tile([rho0, 0., p0], (n, 1))
        phi = potential(r, vc, rout)
        gas = conserved(jnp.asarray(q0), GAMMA)
        gas = gas.at[:, 2].add(gas[:, 0]*phi)
        U0 = volumes(x0)[:, None]*jnp.column_stack((gas, jnp.zeros(n)))
        start = (guard/coeff)**(1/eta)

        def analytic(t):
            speed = jnp.where(t < start, 0., eta*coeff*jnp.maximum(t, start)**(eta-1))
            return jnp.maximum(guard, coeff*t**eta), speed

        if field_cells:
            motion = redistribute(x0, rsrc, analytic, cooling, conductivity, reference, field_cells, cooling_cells)
        else:
            shape = (mesh(n, rin, rsrc, rout, rout) - x0)/(rout-guard)

            def motion(t, x, q):
                def move(dt):
                    return x0 + shape*(analytic(t+dt)[0]-guard)
                return shape*analytic(t)[1], jnp.where(t < start, start-t, jnp.inf), move

    times = np.linspace(t0, end, frames+1)
    n = len(U0)
    # Redistribution brings more of the mesh into the subcycled shell.
    width = n//2 if field_cells else n//3
    if refine_from is not None:
        old_n = len(data["q"][-1])
        width = max(width, n-old_n+old_n//8)
    r = centers(x0)
    phi = potential(r, vc, rout)
    weight = jnp.where(r < rsrc, volumes(x0), 0.)
    src = weight[:, None]/weight.sum() * jnp.array([mdot, pdot, power, mdot])
    src = src.at[:, 2].add(src[:, 0]*phi)
    vmax = np.sqrt(2*power/mdot)
    gravity = (vc, rout)
    step = timestepper(motion, src, vmax, gravity, reservoir, cooling, conductivity, cfl, reference, width)
    state = State(t0, x0, U0, jnp.zeros(n), jnp.zeros(4), 0., 0, 0, 0,
                  jnp.zeros(2), jnp.full(n, jnp.inf), 1.)
    snapshots = []
    for state, seconds in integrate(times, state, step, history):
        _, edges, U, rad, out, force, steps, fine, retries, peaks, *_ = state
        q = np.asarray(primitives(jnp.asarray(U), edges, gravity))
        snapshots.append((edges, q, U, rad, out, force, steps, fine, retries, tracer_contact(edges, q[:, 3])))
    result = snapshot_data(times, snapshots, src, cfl, seconds, peaks)
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.t, cooling.rate))
    return dict(field_cells=field_cells, cooling_cells=cooling_cells, analytic=coeff*times**eta,
                inflow=inflow, rho0=rho0, injection=np.array([mdot, pdot, power]),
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
    injected = (np.asarray(times)-times[0])[:, None]*np.asarray(src).sum(0)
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
    for key in ("vc", "rho0", "p0", "rin", "rsrc", "rout", "end", "cfl", "conductivity"):
        parser.add_argument("--"+key, type=float)
    parser.add_argument("--field-cells", type=float, help="Redistribute faces during launch for this many cells per cold-edge Field length (off by default)")
    parser.add_argument("--cooling-cells", type=float,
                        help="Cells per local cooling length through the shocked layer with --field-cells (default 16)")
    parser.add_argument("--n", type=int, help="Number of spherical shells")
    parser.add_argument("--frames", type=int, help="Number of output intervals")
    parser.add_argument("--amplitude", type=float, default=3., help="Power law normalization, zero disables cooling")
    parser.add_argument("--exponent", type=float, default=0.)
    parser.add_argument("--cutoff", type=float, default=.0025)
    parser.add_argument("--table", type=Path, help="Two whitespace-separated columns T and Lambda")
    parser.add_argument("--refine-from", type=Path, help="Resolve a cold shell from the last snapshot of a run")
    parser.add_argument("--out", type=Path, default=Path("output/wind.npz"))
    args = vars(parser.parse_args())
    path, table = args.pop("out"), args.pop("table", None)
    amp, index, cutoff = args.pop("amplitude"), args.pop("exponent"), args.pop("cutoff")
    cooling = Cooling(*np.loadtxt(table, unpack=True)) if table else (
        None if amp == 0 else Cooling.power_law(amp, index, cutoff))
    if "refine_from" in args:
        if path.resolve() == args["refine_from"].resolve():
            parser.error("Choose a different output path for the refined run")
        with np.load(args["refine_from"]) as saved:
            args["refine_from"] = {k: saved[k] for k in ("t", "edges", "q", "U", "injection", "rsrc", "vc",
                                                        "inflow", "rho0", "cooling", "conductivity") if k in saved}
    result = simulate(**args, cooling=cooling, history=path.with_suffix(".hst"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    print(path, "steps", result["steps"][-1], "substeps", result["substeps"][-1],
          "seconds", result["seconds"], "radiated", result["radiated"][-1],
          "peak cooling and conduction changes", result["thermal_peak"],
          "max budget errors", abs(result["residual"]).max(0))
