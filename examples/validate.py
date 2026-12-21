"""Check heat transport, a radiative shell and a gravitationally confined wind."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np

from movingmesh.bubble import bubble
from movingmesh.history import read_history
from movingmesh.physics import Transport, conduct, conductance
from movingmesh.radial import centers, volumes
from movingmesh.wind import simulate


def check_transport():
    # A sharp temperature jump with unequal masses exercises both fluxes.
    x = jnp.array([1., 2., 3., 4.])
    r = centers(x)
    rho, t = jnp.array([1., 2., 3.]), jnp.array([1., 4., 4.])
    m, v = rho*volumes(x), jnp.zeros_like(t)
    mix = Transport(diffusivity=.2)
    np.testing.assert_allclose(mix.background(t, rho, v, r), rho*mix.diffusivity)
    hot = Transport(spitzer=10., saturation=.01)
    combined = hot._replace(diffusivity=mix.diffusivity)
    d = conductance(t, rho, v, x, r, mix)[0]
    sp = conductance(t, rho, v, x, r, hot)[0]
    total, _, cap = conductance(t, rho, v, x, r, combined)
    np.testing.assert_allclose(total, d+sp)
    assert .99*cap[0] < 3*sp[0] < cap[0] < 3*total[0]
    after = conduct(t, rho, v, m, x, r, .01, combined)
    np.testing.assert_allclose(m@after, m@t, rtol=1.e-13)


def check_uniform():
    with TemporaryDirectory() as directory:
        path = Path(directory)/"wind.hst"
        run = simulate(n=128, cfl=.175, field_cells=1, cooling_cells=4,
                       end=.7, frames=700, history=path, conductivity=1.e-5)
        history = read_history(path)
        steps = history[history["level"] == 0]  # Includes all fine-step losses.
        del history

    late = steps[steps["t"] > .5]
    power = np.array([late[key].sum() for key in ("dE_cd", "dE_fs")])/late["dt"].sum()
    print("Uniform mean contact and shock power", power)
    np.testing.assert_allclose(power, [.14261, .30787], rtol=.02)
    np.testing.assert_allclose(steps["dE_rad"].sum(), run["radiated"][-1], rtol=1.e-10)
    assert run["thermal_peak"].max() <= .05 and abs(run["residual"]).max() < 1.e-9


def check_fallback():
    # A continuous wind must be able to stall and fall back through the source.
    run = bubble(4, 10, 2, fp=1, alpha=0, n=192, end=6, frames=120)
    r, x = run["contact"], run["edges"]
    k = (x.shape[1]-1)//2
    outside = r > x[0, k]
    error = abs(x[:, k]-r)/(x[:, k+1]-x[:, k])
    print("Maximum contact radius and tracking error in cells", np.nanmax(r), error[outside].max())
    assert np.nanmax(r) > 1.5 and np.any(r[np.nanargmax(r):] < 1.)
    assert error[outside].max() < 1
    assert abs(run["residual"][:, 2]).max() < 1.e-9 * run["injection"][2]*run["t"][-1]


if __name__ == "__main__":
    check_transport()
    check_uniform()
    check_fallback()
