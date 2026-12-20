"""A continuously driven spherical wind bubble on an analytically moving mesh."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .physics import GAMMA, Cooling, conduct, cooling_flow, potential
from .radial import centers, primitives, stage, volumes
from .riemann import conserved


def contact_law(power, density_scale, omega):
    """Energy-driven thin-shell estimate R = C t^eta in rho = K r^-omega."""
    eta = 3 / (5 - omega)
    c = (3 - omega)*power / (2*np.pi*density_scale*eta*((4-omega)*eta-1)*(1+2*eta))
    return c**(1/(5-omega)), eta


def mesh(n, rin, rsrc, rout, radius):
    """Stationary source shells, moving wind shells, then graded external shells."""
    ns, k = max(2, n//32), n//2
    s = jnp.linspace(0., 1., n-k+1)
    return jnp.concatenate((jnp.linspace(rin, rsrc, ns+1)[:-1],
                            jnp.linspace(rsrc, radius, k-ns+1)[:-1],
                            radius + (rout-radius)*s[:-1]*(.4+.6*s[:-1]), jnp.array([rout])))


def tracer_contact(x, fraction):
    """Outermost downward crossing of half wind by mass, if present."""
    crossings = np.flatnonzero((fraction[:-1] >= .5) & (fraction[1:] < .5))
    if not len(crossings):
        return np.nan
    i = crossings[-1]
    r = np.asarray(centers(x))
    return r[i] + (r[i+1]-r[i])*(fraction[i]-.5)/(fraction[i]-fraction[i+1])


def thermal_step(U, x, dt, vc, cooling, conductivity, *, cool_first):
    rho, velocity, p, _ = primitives(U, x, vc).T
    temp = p/rho
    cv = U[:, 0]/(GAMMA-1)

    def diffuse(t):
        if not callable(conductivity) and conductivity == 0:
            return t
        return conduct(t, velocity, U[:, 0], x, centers(x), dt, conductivity)

    before = temp if cool_first else diffuse(temp)
    cooled = before if cooling is None else cooling.cooled(before, rho, dt)
    loss = cv * (before-cooled)
    final = diffuse(cooled) if cool_first else cooled
    return U.at[:, 2].add(cv*(final-temp)), loss.sum()


def valid(q):
    return (jnp.all(jnp.isfinite(q)) & jnp.all(q[:, ::2] > 0.)
            & jnp.all((q[:, 3] >= -1.e-10) & (q[:, 3] <= 1.+1.e-10)))


def simulate(mdot=.01, pdot=.14, power=1., *, inflow=0., vc=1., rho0=1., p0=.0025,
             cooling=Cooling.power_law(3., 0., .0025), conductivity=0.,
             rin=.01, rsrc=.04, rout=3., n=256, end=1., frames=50, cfl=.35):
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
        return x0 + shape*(jnp.maximum(guard, coeff*t**eta)-guard)

    def step(state, stop):
        t, U, out, force, rad, steps, retries, fraction = state
        x = grid(t)
        q = primitives(U, x, vc)
        speed = shape * (eta*coeff*jnp.maximum(t, start)**(eta-1))
        signal = abs(q[:, 1]) + jnp.sqrt(GAMMA*q[:, 2]/q[:, 0]) + jnp.maximum(speed[1:], speed[:-1])
        dt = cfl*jnp.minimum((x[1]-x[0])/vmax, jnp.min(jnp.diff(x)/signal))
        dt = fraction*jnp.minimum(dt, stop-t)
        xn = grid(t+dt)
        first, loss1 = thermal_step(U, x, .5*dt, vc, cooling, conductivity, cool_first=True)
        pred, f1, g1 = stage(first, primitives(first, x, vc), x, x, xn, dt, vc, reservoir, src)
        qp = primitives(pred, xn, vc)
        correct, f2, g2 = stage(pred, qp, xn, x, xn, dt, vc, reservoir, src)
        gas = .5*(first+correct)
        final, loss2 = thermal_step(gas, xn, .5*dt, vc, cooling, conductivity, cool_first=False)
        ok = (valid(qp) & valid(primitives(gas, xn, vc)) & valid(primitives(final, xn, vc))
              & jnp.all(jnp.diff(xn) > 0.) & (t+dt > t))
        accepted = (t+dt, final, out+.5*(f1+f2), force+.5*(g1+g2), rad+loss1+loss2, steps+1, retries, 1.)
        rejected = (t, U, out, force, rad, steps, retries+1, fraction*.5)
        return jax.lax.cond(ok, lambda: accepted, lambda: rejected)

    @jax.jit
    def advance(state, stop):
        return jax.lax.while_loop(lambda s: (s[0] < stop) & (s[-1] > 2.**-14),
                                  lambda s: step(s, stop), state)

    times = np.linspace(0., end, frames+1)
    state = (0., U0, jnp.zeros(4), 0., 0., 0, 0, 1.)
    snapshots = []
    for i, stop in enumerate(times):
        if i:
            state = advance(state, stop)
        t, U, out, force, rad, steps, retries, _ = jax.device_get(state)
        if t != stop:
            raise FloatingPointError(f"Invalid thermal, tracer or hydrodynamic state at t={t:.9g}")
        edges = grid(t)
        q = np.asarray(primitives(U, edges, vc))
        net = U.sum(0) - np.asarray(U0).sum(0) - t*np.asarray(src).sum(0) + out
        net[1] -= force
        net[2] += rad
        contact = tracer_contact(edges, q[:, 3])
        snapshots.append((edges, q, U, out, force, rad, steps, retries, net, contact))
    result = dict(zip(("edges", "q", "U", "outward", "force", "radiated", "steps", "retries", "residual", "contact"),
                      map(np.asarray, zip(*snapshots))))
    curve = np.empty((0, 2)) if cooling is None else np.column_stack((cooling.t, cooling.rate))
    return dict(t=times, analytic=coeff*times**eta, injection=np.array([mdot, pdot, power]),
                source=np.asarray(src).sum(0), rsrc=rsrc, vc=vc, inflow=inflow, gamma=GAMMA,
                cooling=curve, conductivity="callable" if callable(conductivity) else conductivity, **result)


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
    result = simulate(**args, cooling=cooling)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **result)
    print(path, "steps", result["steps"][-1], "radiated", result["radiated"][-1],
          "max budget errors", abs(result["residual"]).max(0))
