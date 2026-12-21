"""Reproduce the 128-cell radiative shell benchmarks from wind launch."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np

from movingmesh.history import read_history
from movingmesh.physics import Cooling, Transport, conduct, conductance
from movingmesh.radial import centers, volumes
from movingmesh.wind import simulate


def check_transport():
    # A sharp temperature jump with unequal masses exercises both fluxes.
    x = jnp.array([1., 2., 3., 4.])
    r = centers(x)
    rho, t = jnp.array([1., 2., 3.]), jnp.array([1., 4., 4.])
    m, v = rho*volumes(x), jnp.zeros_like(t)
    mix = Transport(diffusivity=.2)
    hot = Transport(spitzer=10., saturation=.01)
    combined = hot._replace(diffusivity=mix.diffusivity)
    d = conductance(t, rho, v, x, r, mix)[0]
    sp = conductance(t, rho, v, x, r, hot)[0]
    total, _, cap = conductance(t, rho, v, x, r, combined)
    np.testing.assert_allclose(total, d+sp)
    assert .99*cap[0] < 3*sp[0] < cap[0] < 3*total[0]
    after = conduct(t, rho, v, m, x, r, .01, combined)
    np.testing.assert_allclose(m@after, m@t, rtol=1.e-13)


def validate(name, end, frames, since, expected, **physics):
    with TemporaryDirectory() as directory:
        path = Path(directory)/"wind.hst"
        run = simulate(n=128, cfl=.175, field_cells=1, cooling_cells=4,
                       end=end, frames=frames, history=path, **physics)
        history = read_history(path)
        steps = history[history["level"] == 0]  # Includes all fine-step losses.
        del history

    late = steps[steps["t"] > since]
    power = np.array([late[key].sum() for key in ("dE_cd", "dE_fs")])/late["dt"].sum()
    print(name, "mean contact and shock power", power)
    np.testing.assert_allclose(power, expected, rtol=.02)
    np.testing.assert_allclose(steps["dE_rad"].sum(), run["radiated"][-1], rtol=1.e-10)
    assert run["thermal_peak"].max() <= .05 and abs(run["residual"]).max() < 1.e-9


if __name__ == "__main__":
    check_transport()
    validate("Uniform", .7, 700, .5, [.14261, .30787], conductivity=1.e-5)
    # Weak cooling at the initial halo temperature, strong cooling behind the shock.
    curve = Cooling(*np.loadtxt(Path(__file__).with_name("inflow.dat"), unpack=True))
    validate("Inflow", .3, 150, .2, [.18368, .26665], inflow=.005, vc=.3,
             cooling=curve, conductivity=1.e-4)
