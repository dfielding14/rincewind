"""Reproduce the 128-cell radiative shell benchmarks from wind launch."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from movingmesh.history import read_history
from movingmesh.physics import Cooling
from movingmesh.wind import simulate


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
    validate("Uniform", .7, 700, .5, [.14261, .30787], conductivity=1.e-5)
    # Weak cooling at the initial halo temperature, strong cooling behind the shock.
    curve = Cooling([.01, .055, .058, .061, .07, 1., 4.], [10., 10., .03, .03, 10., 10., .03])
    validate("Inflow", .3, 150, .2, [.18368, .26665], inflow=.005, vc=.3,
             cooling=curve, conductivity=1.e-4)
