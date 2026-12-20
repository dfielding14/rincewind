"""A continuously driven spherical wind bubble on an analytically moving mesh."""

import argparse
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .history import BATCH, COLUMNS, history_file, record, tracer_contact
from .physics import GAMMA, Cooling, conduct, cooling_flow, potential
from .radial import centers, primitives, rate, volumes
from .riemann import conserved


def contact_law(power, density_scale, omega):
    """Energy-driven thin-shell estimate R = C t^eta in rho = K r^-omega."""
    eta = 3 / (5 - omega)
    c = (3 - omega)*power / (2*np.pi*density_scale*eta*((4-omega)*eta-1)*(1+2*eta))
    return c**(1/(5-omega)), eta


def mesh(n, rin, rsrc, rout, radius):
    """Grade both sides of the analytic contact, keeping the source fixed."""
    ns, k = max(2, n//32), n//2
    u = jnp.linspace(1., 0., k-ns+1)[:-1]
    v = jnp.linspace(0., 1., n-k+1)[:-1]
    # Use 10% of the mean width on the wind side, 4% on the longer outer side.
    inner = u*(.10 + .90*u**3)
    outer = v*(.04 + .96*v**3)
    return jnp.concatenate((jnp.linspace(rin, rsrc, ns+1)[:-1],
                            rsrc + (radius-rsrc)*(1-inner),
                            radius + (rout-radius)*outer, jnp.array([rout])))


def thermal_step(U, x, dt, vc, cooling, conductivity, *, cool_first, diffusion=conduct):
    rho, velocity, p, _ = primitives(U, x, vc).T
    temp = p/rho
    cv = U[:, 0]/(GAMMA-1)

    def diffuse(t):
        if not callable(conductivity) and conductivity == 0:
            return t
        return diffusion(t, velocity, U[:, 0], x, centers(x), dt, conductivity)

    before = temp if cool_first else diffuse(temp)
    cooled = before if cooling is None else cooling.cooled(before, rho, dt)
    loss = cv * (before-cooled)
    final = diffuse(cooled) if cool_first else cooled
    # Test actual split changes, including the cutoff and nonlinear heat flux.
    heat = abs(final-cooled)/cooled if cool_first else abs(before-temp)/temp
    change = jnp.stack(((before-cooled)/before, heat))
    return U.at[:, 2].add(cv*(final-temp)), loss, change


def valid(q):
    return (jnp.all(jnp.isfinite(q)) & jnp.all(q[:, ::2] > 0.)
            & jnp.all((q[:, 3] >= -1.e-10) & (q[:, 3] <= 1.+1.e-10)))


def hydro_step(U, x, xn, dt, vc, reservoir, src):
    """RK2 with the exact swept volume of each moving spherical face."""
    area = (4*jnp.pi/3)*(x*x+x*xn+xn*xn)
    speed = (xn-x)/dt

    def rhs(state, edges):
        q = primitives(state, edges, vc)
        du, flux, force = rate(q, edges, area, speed, vc, reservoir)
        return dt*(du+src), dt*flux, dt*force, valid(q)

    a, fa, ga, ok0 = rhs(U, x)
    b, fb, gb, ok1 = rhs(U+a, xn)
    return .5*(U+(U+a+b)), .5*(fa+fb), .5*(ga+gb), ok0 & ok1


def split_step(U, x, xn, dt, src, cooling, conductivity, diffusion, vc=0., reservoir=None):
    """Cool, conduct, advance hydro, conduct, cool. Both clocks use this update."""
    first, l1, p1 = thermal_step(U, x, .5*dt, vc, cooling, conductivity, cool_first=True, diffusion=diffusion)
    gas, flux, force, ok = hydro_step(first, x, xn, dt, vc, reservoir, src)
    final, l2, p2 = thermal_step(gas, xn, .5*dt, vc, cooling, conductivity, cool_first=False, diffusion=diffusion)
    ok &= valid(primitives(gas, xn, vc)) & valid(primitives(final, xn, vc)) & jnp.all(jnp.diff(xn) > 0.)
    loss = l1+l2
    heat = (first[:, 2]-U[:, 2]) + (final[:, 2]-gas[:, 2]) + loss
    return final, flux, force, loss, heat, jnp.maximum(p1, p2), ok


def simulate(mdot=.01, pdot=.14, power=1., *, inflow=0., vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35, diffusion=conduct, history=None):
    """Return snapshots and integrated source, boundary, force and cooling budgets."""
    if not (np.isfinite([mdot, pdot, power, inflow, vc, rho0, p0, rin, rsrc, rout, end, cfl]).all()
            and mdot > 0 and power > 0 and 0 <= pdot <= np.sqrt(2*mdot*power)):
        raise ValueError("Use finite inputs, positive wind mass and energy, and 0 <= pdot <= sqrt(2 mdot power)")
    if not (0 < rin < rsrc < rout and 0 < cfl <= .5 and end > 0
            and isinstance(n, (int, np.integer)) and n >= 16 and isinstance(frames, (int, np.integer)) and frames >= 1
            and inflow >= 0 and rho0 > 0 and p0 > 0):
        raise ValueError("Check radii, atmosphere, resolution, end time and CFL")
    if not callable(conductivity) and not 0 <= conductivity < np.inf:
        raise ValueError("Conductivity must be nonnegative and finite")
    if inflow:
        ambient, density_scale = cooling_flow(rin, rout, vc, inflow, cooling)
        reservoir = ambient(np.asarray(rout))
        omega = 1.5
    else:
        vc, reservoir, density_scale, omega = 0., None, rho0, 0.
    coeff, eta = contact_law(power, density_scale, omega)
    # The early similarity solution starts at zero with infinite speed.
    guard = rsrc + min(rsrc, .1*(rout-rsrc))
    if coeff*end**eta >= rout:
        raise ValueError("Analytic contact leaves the grid. Increase rout or reduce end")
    x0 = mesh(n, rin, rsrc, rout, guard)
    shape = (mesh(n, rin, rsrc, rout, rout) - x0)/(rout-guard)
    r = centers(x0)
    q0 = ambient(np.asarray(r)) if inflow else np.tile([rho0, 0., p0], (n, 1))
    phi = potential(r, vc, rout)
    gas = conserved(jnp.asarray(q0), GAMMA)
    gas = gas.at[:, 2].add(gas[:, 0]*phi)
    U0 = volumes(x0)[:, None]*jnp.column_stack((gas, jnp.zeros(n)))
    weight = jnp.where(r < rsrc, volumes(x0), 0.)
    src = weight[:, None]/weight.sum() * jnp.array([mdot, pdot, power, mdot])
    src = src.at[:, 2].add(src[:, 0]*phi)
    vmax = np.sqrt(2*power/mdot)
    start = (guard/coeff)**(1/eta)

    def grid(t):
        x = x0 + shape*(jnp.maximum(guard, coeff*t**eta)-guard)
        speed = shape * (eta*coeff*jnp.maximum(t, start)**(eta-1))
        return x, speed

    times = np.linspace(0., end, frames+1)
    result = evolve(times, U0, src, grid, vmax, vc, reservoir, cooling, conductivity, cfl,
                    diffusion=diffusion, history=history, rho0=rho0)
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.t, cooling.rate))
    return dict(analytic=coeff*times**eta, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, inflow=inflow, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


def evolve(times, U0, src, grid, vmax, vc, reservoir, cooling, conductivity, cfl, drift=None, diffusion=conduct,
           history=None, rho0=1.):
    """Advance shell integrals from times[0]. Optional drift adds local face velocities."""
    n = len(U0)

    def step(state, stop, rows, used):
        t, U, out, force, rad, steps, retries, peaks, cap, offset, fraction = state
        x, speed = grid(t)
        x = x + offset
        q = primitives(U, x, vc)
        v = q[:, 1]
        sound = jnp.sqrt(GAMMA*q[:, 2]/q[:, 0])
        if drift is None:
            # Bound both stationary and moving faces at the analytic startup.
            extra = 0.
            signal = abs(v) + sound + jnp.maximum(speed[1:], speed[:-1])
        else:
            extra = drift(x, q)
            w = speed + extra
            signal = sound + jnp.maximum(abs(v-w[1:]), abs(v-w[:-1]))
        dt = cfl*jnp.minimum((x[1]-x[0])/vmax, jnp.min(jnp.diff(x)/signal))
        dt = fraction*jnp.minimum(jnp.minimum(dt, cap), stop-t)
        next_offset = offset + dt*extra
        xn = grid(t+dt)[0] + next_offset
        final, flux, force_step, loss, _, change, ok = split_step(
            U, x, xn, dt, src, cooling, conductivity, diffusion, vc, reservoir)
        peak = change.max(axis=1)
        ok &= (peak.max() <= .05) & (t+dt > t)
        accepted = (t+dt, final, out+(flux[-1]-flux[0]), force+force_step.sum(), rad+loss, steps+1, retries,
                    jnp.maximum(peaks, peak), .045*dt/peak.max(), next_offset, 1.)
        rejected = (t, U, out, force, rad, steps, retries+1, peaks, cap, offset, fraction*.5)
        if rows is not None:
            rows = record(rows, used, t+dt, dt, 0, final, xn, loss, cooling, vc, rho0)
            used += ok
        return jax.lax.cond(ok, lambda: accepted, lambda: rejected), rows, used

    offset = 0. if drift is None else jnp.zeros(n+1)
    state = (times[0], U0, jnp.zeros(4), 0., jnp.zeros(n), 0, 0, jnp.zeros(2), jnp.inf, offset, 1.)
    snapshots = []
    for state, seconds in integrate(times, state, step, 2.**-30, history):
        t, U, out, force, rad, steps, retries, peaks, _, offset, _ = state
        edges = grid(t)[0] + offset
        q = np.asarray(primitives(U, edges, vc))
        snapshots.append((edges, q, U, rad, out, force, steps, retries, tracer_contact(edges, q[:, 3])))
    return snapshot_data(times, snapshots, "contact", src, cfl, seconds, peaks)


def integrate(times, state, step, min_fraction, history):
    """Run compiled batches between snapshots. Only the accepted prefix is durable."""
    @jax.jit
    def advance(state, stop, rows):
        def more(carry):
            s, _, used = carry
            return (s[0] < stop) & (s[-1] > min_fraction) & (used < BATCH)

        return jax.lax.while_loop(more, lambda c: step(c[0], stop, c[1], c[2]), (state, rows, 0))

    seconds = 0.
    with history_file(history) as stream:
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
            if host[0] != stop:
                raise FloatingPointError(f"Could not find a physical step satisfying thermal limits at t={host[0]:.9g}")
            yield host, seconds


def snapshot_data(times, rows, extra, src, cfl, seconds, peaks):
    """Assemble snapshots and integrate the source and boundary budgets once."""
    keys = ("edges", "q", "U", "shell_radiated", "outward", "force", "steps", "retries", extra)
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
    parser.add_argument("--n", type=int, help="Number of spherical shells")
    parser.add_argument("--frames", type=int, help="Number of output intervals")
    parser.add_argument("--amplitude", type=float, default=3., help="Power law normalization, zero disables cooling")
    parser.add_argument("--exponent", type=float, default=0.)
    parser.add_argument("--cutoff", type=float, default=.0025)
    parser.add_argument("--table", type=Path, help="Two whitespace-separated columns T and Lambda")
    parser.add_argument("--out", type=Path, default=Path("output/wind.npz"))
    args = vars(parser.parse_args())
    path, table = args.pop("out"), args.pop("table", None)
    amp, index, cutoff = args.pop("amplitude"), args.pop("exponent"), args.pop("cutoff")
    cooling = Cooling(*np.loadtxt(table, unpack=True)) if table else (
        None if amp == 0 else Cooling.power_law(amp, index, cutoff))
    result = simulate(**args, cooling=cooling, history=path.with_suffix(".hst"))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    print(path, "steps", result["steps"][-1], "seconds", result["seconds"], "radiated", result["radiated"][-1],
          "peak cooling and conduction changes", result["thermal_peak"],
          "max budget errors", abs(result["residual"]).max(0))
