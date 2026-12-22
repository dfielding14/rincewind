"""Synthetic fine-step CPU workload. Never use this resampling as a wind solution."""

import jax
import jax.numpy as jnp
import numpy as np

from rincewind.advance import THERMAL_LIMIT, split_step
from rincewind.physics import GAMMA, Cooling, Transport, potential
from rincewind.radial import centers, volumes
from rincewind.riemann import conserved


def make_patch(n, archive):
    """Build a repeatable timing window from the fiducial 1024-cell shell.

    The array length includes overlap and guards. The window prescribes unit
    face velocity and a small fixed dt, omitting the outer mesh and timestep
    controller. Call run(1) before timing to compile and warm the solver.
    """
    with np.load(archive) as data:
        i, = np.flatnonzero(data["t"] == .5)
        if (data["alpha"] != 0 or data["diffusivity"] != 1.e-3
                or data["sonic"] != 10 or data["energy"] != 30 or data["speed"] != 8):
            raise ValueError("Expected the fiducial flat-cooling wind")
        edges, profile = data["edges"][i], data["q"][i]
        if profile.shape != (1024, 4) or profile.dtype != np.float64:
            raise ValueError("Expected the 1024-cell FP64 pilot archive")
        cooling = Cooling(*data["cooling"].T)

    # Start just outside the injection region. Interpolating in cell index
    # retains the pilot's concentration of faces around the radiative shell.
    m = n//2 + 20
    u = np.linspace(256., 788., m+1)
    x = np.interp(u, np.arange(len(edges)), edges)
    q = np.column_stack([np.interp(.5*(u[1:]+u[:-1]), np.arange(1024)+.5, y)
                         for y in profile.T])
    gravity = (1., 100.)
    transport = Transport(diffusivity=1.e-3)
    dx = np.diff(x).min()
    speed = np.max(abs(q[:, 1]-1.) + np.sqrt(GAMMA*q[:, 2]/q[:, 0]))
    dt = .001*min(dx/speed, dx**2/transport.diffusivity)
    x, q = jnp.asarray(x), jnp.asarray(q)
    gas = conserved(q[:, :3], GAMMA)
    gas = gas.at[:, 2].add(q[:, 0]*potential(centers(x), *gravity))
    initial = volumes(x)[:, None]*jnp.column_stack((gas, q[:, 0]*q[:, 3]))

    @jax.jit
    def advance(U, edges, h, steps):
        def body(_, state):
            gas, left, rad, boundary, good = state
            right = left + h
            gas, flux, _, loss, _, change, ok, _ = split_step(
                gas, left, right, h, 0., cooling, transport, gravity, None)
            return (gas, right, rad+loss.sum(), boundary+flux[-1]-flux[0],
                    good & ok & (change.max() <= THERMAL_LIMIT))

        state = (U, edges, 0., jnp.zeros(4), True)
        final, _, rad, boundary, good = jax.lax.fori_loop(0, steps, body, state)
        total = final.sum(axis=0)
        net = (total-U.sum(axis=0)+boundary).at[2].add(rad)
        closed = jnp.all(abs(net[::2]) <= 1.e-9*jnp.sum(abs(U[:, ::2]), axis=0))
        return good & closed, total[0], total[2], rad

    def run(steps):
        if not isinstance(steps, (int, np.integer)) or not 1 <= steps <= 256:
            raise ValueError("Use 1 to 256 steps per patch window")
        steps = int(steps)
        ok, mass, energy, rad = jax.device_get(advance(initial, x, dt, steps))
        if not ok or not np.isfinite([mass, energy, rad]).all():
            raise FloatingPointError("Invalid fine-patch state or conservation failure")
        return dict(steps=steps, mass=float(mass), energy=float(energy), radiated=float(rad))

    return run
