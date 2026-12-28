"""How finely must we resolve radial velocity to recover a tracer line?"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.cloud_moments import CloudEnsemble
from rincewind.cloud_packets import SelectiveCapture
from rincewind.cloud_sources import CP, exchange_cells
from rincewind.clouds import Clouds, Exchange, Sizes
from rincewind.cold_flow import velocity


def growth(s, model, cooling):
    return Exchange(s.M)


growth.retained_mass = True
rule = SelectiveCapture(fraction=.15, variance=.005)


def accrete(bins, steps=16):
    """A closed cell, in units of initial cold mass and wind speed."""
    sizes = Sizes([1.], [1.]).resolve_velocity(np.arange(1, bins)/bins)
    clouds = Clouds(0., 0., sizes, .01, law=growth, population="sectional")
    # No ions in this calculation. The last column stores layer enthalpy.
    hot = jnp.array([[10., 10., 20., 10., 0.]])
    cold = jnp.zeros((bins, 1, 6)).at[0, 0].set(jnp.array([1., 0., CP*.01, 0., 1., CP*.01]))
    # Midpoint integration of dM/dt=M gives a factor 1+dt+dt²/2 per step.
    dt = np.sqrt(2.*1.5**(1./steps)-1.)-1.

    def step(i, state):
        u, c, original, loss, spread, peak = state
        u, c, b, change = exchange_cells(u, c, jnp.ones(1), 0., dt, clouds,
                                         temperature=.01, retained_mass=original,
                                         binary=False, selective=rule)
        return (u, c, b.retained_mass, loss+b.projection_loss.sum(),
                spread+b.capture_spread.sum(), jnp.maximum(peak, change))

    initial = hot, cold, cold[..., 0], 0., 0., 0.
    _, c, original, loss, spread, peak = jax.lax.fori_loop(0, steps, step, initial)
    if not peak <= clouds.step_fraction:
        raise ValueError("Increase the number of steps")
    lines = []
    for m in (c[..., 0], original, c[..., 3]):
        v = velocity(c)
        mean = np.average(v, weights=m)
        width = np.sqrt(np.average((v-mean)**2, weights=m))
        lines.append((mean, width))
    return np.array(lines), float(loss/spread)


def exact():
    seed = CloudEnsemble.uniform(1., 0., labels=(1., 0.))
    tail, _ = seed.capture(.5, 1., rule.fraction, variance=rule.variance, labels=(0., 1.))
    return np.array([tail.line(label)[1:] for label in (None, 0, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    print("Centroid and dispersion in km/s for a 1000 km/s wind")
    print("Bins      All clouds       Original       Captured       Projection / spread")

    def report(label, values, cost):
        pairs = "  ".join(f"{v:6.1f} {s:6.1f}" for v, s in 1000.*values)
        print(f"{label:>5}   {pairs}       {cost}")

    report("Exact", exact(), "0")
    for bins in args.bins:
        lines, cost = accrete(bins, args.steps)
        report(bins, lines, f"{cost:.4g}")


if __name__ == "__main__":
    main()
