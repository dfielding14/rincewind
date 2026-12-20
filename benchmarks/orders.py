"""Compare wind methods on one CPU. Run after an editable install from the project root."""
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from movingmesh.physics import GAMMA, Cooling
from movingmesh.radial import volumes
from movingmesh.riemann import conserved
from movingmesh.wind import hydro_step, simulate


def smooth(n, reconstruction, integrator):
    """Move the grid through static gas with rho = 1 + r^3 and uniform pressure."""
    start = jnp.linspace(1., 2., n+1)
    shape = jnp.sin(jnp.pi*jnp.clip((start-1.125)/.75, 0., 1.))**4
    dt = .05/n

    def grid(t):
        return start+shape*(t+3*t*t)

    def exact(x):
        rho = 1+.5*(x[1:]**3+x[:-1]**3)
        q = jnp.column_stack((rho, 0*rho, .1+0*rho))
        return jnp.column_stack((conserved(q, GAMMA), 0*rho))*volumes(x)[:, None]

    @jax.jit
    def advance(u):
        def step(i, state):
            t = i*dt
            return hydro_step(state, grid(t), grid(t+dt), dt, 0., None, 0., reconstruction, integrator,
                              shape*(1+6*t), shape*(1+6*(t+dt)))[0]
        return jax.lax.fori_loop(0, n, step, u)

    initial, ref = exact(grid(0.)), exact(grid(.05))
    result = advance(initial).block_until_ready()
    error = float(abs(result[:, 0]-ref[:, 0]).sum()/ref[:, 0].sum())
    samples = []
    for _ in range(7):
        then = perf_counter()
        advance(initial).block_until_ready()
        samples.append(perf_counter()-then)
    return error, np.median(samples)


def run(ambient, n, label, *, cool_limit=0., conduct_limit=0., **kwargs):
    path = Path("output/orders") / f"{ambient}-{n}-{label}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if ambient == "table":
        kwargs["cooling"] = Cooling([.0025, .02, .2, 1., 20.], [30., 20., 5., 3., .3])
    result = simulate(n=n, conductivity=1.e-5, inflow=.003 if ambient == "inflow" else 0.,
                      cool_limit=cool_limit, conduct_limit=conduct_limit, **kwargs)
    assert np.max(abs(result["residual"])) < 1.e-9
    np.savez_compressed(path, **result)
    print(path.stem, f'{result["seconds"]:.3f}s', result["steps"][-1], result["retries"][-1],
          result["thermal_peak"].round(4), result["contact"][-1], result["radiated"][-1], flush=True)
    return result


if __name__ == "__main__":
    for rec, rk in (("plm", "rk2"), ("ppm", "rk2"), ("plm", "rk3"), ("ppm", "rk3")):
        previous = None
        for n in (64, 128, 256, 512):
            error, seconds = smooth(n, rec, rk)
            print(rec, rk, n, error, seconds, np.log2(previous/error) if previous else 0.)
            previous = error

    methods = {"base": {}, "ppm": dict(reconstruction="ppm"), "rk3": dict(integrator="rk3"),
               "both": dict(reconstruction="ppm", integrator="rk3"), "sdirk2": dict(diffusion="sdirk2")}
    for ambient in ("uniform", "inflow"):
        # Isolate hydro choices, then test the combinations with both limits enabled.
        for n in (128, 256, 512):
            for label, options in methods.items():
                run(ambient, n, label, **options)
        for n, label in [(224, "ppm"), (224, "rk3"), (192, "both"), (1024, "base"), (1024, "ppm")]:
            run(ambient, n, label, **methods[label])
        run(ambient, 1024, "limits05", cool_limit=.05, conduct_limit=.05)
        for label in ("ppm", "rk3", "both", "sdirk2"):
            run(ambient, 256, label+"05", cool_limit=.05, conduct_limit=.05, **methods[label])
        run(ambient, 256, "all05", cool_limit=.05, conduct_limit=.05, diffusion="sdirk2", **methods["both"])

    # Compare the energy radiated in each output interval at fixed spatial resolution.
    for ambient, n in [("uniform", 128), ("uniform", 256), ("inflow", 256), ("table", 128), ("table", 256)]:
        def trial(label, cool, heat, cfl=.35):
            return run(ambient, n, label, cool_limit=cool, conduct_limit=heat, cfl=cfl)["radiated"]

        ref = trial("finer", .00625, .00625, .35/16)
        for label, cool, heat, cfl in [
            ("fine", .0125, .0125, .35/8), ("base", 0., 0., .35), ("cool05", .05, 0., .35),
            ("heat05", 0., .05, .35), ("limits10", .1, .1, .35), ("limits05", .05, .05, .35),
            ("limits025", .025, .025, .35), ("hybrid", .05, .05, .15), ("hybrid10", .1, .1, .15),
        ]:
            radiated = trial(label, cool, heat, cfl)
            print(f"  cooling history error {np.abs(np.diff(radiated-ref)).sum()/ref[-1]:.4%}")
