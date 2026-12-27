"""How far upstream does the addition of cloud wake power change a stirred wind?"""

import argparse
import numpy as np

from rincewind.cascade import Cascade
from rincewind.cc85 import profile
from rincewind.clouds import Clouds
from rincewind.feedback import Wake
from rincewind.physics import Cooling
from rincewind.wind import simulate

MASS = 4.*np.pi


def initial(r, q):
    w = profile(r, 1., MASS, 2.*MASS)
    return np.column_stack([w[k] for k in ("rho", "velocity", "pressure")])


def wind(n, memory, wake):
    """Inject clouds from 2 to 2.25 stellar radii. Toggle only their wake power."""
    eddies = Cascade(.3, .1, .5, 1./3., mixing=.33, separate_wakes=True, flux_memory=memory)
    clouds = Clouds(.2*MASS, .2, 1.e-4, 3.e-4, launch_inner=2., launch_outer=2.25)
    return simulate(MASS, 0., 2.*MASS, fixed=True, perturb=initial,
                    rin=1.e-4, rsrc=1., rout=8.75, n=n, end=20., frames=10, cfl=.35,
                    cooling=Cooling.power_law(.00085, -.7, clouds.temperature),
                    turbulence=eddies, clouds=clouds, wake=Wake(fraction=.5 if wake else 0.))


def response(run, control):
    """Distance upstream and percentage changes in stellar dispersion and temperature."""
    x = run["edges"][-1]
    r = .5*(x[1:]+x[:-1])
    keep = (1.92 < r) & (r < 2.)

    def fields(w):
        rho, _, p, _ = w["q"][-1, keep].T
        return np.array([w["sigma"][-1, keep], p/rho])

    return 2.-r[keep], 100.*(fields(run)/fields(control)-1.)


def figure(path, curves):
    """Plot each cell ahead of the launch surface."""
    import dbfplot
    import matplotlib.pyplot as plt

    dbfplot.use()
    fig, axes = dbfplot.subplots(1, 2, layout="constrained")
    for (name, (x, change)), style in zip(curves.items(), ("s--", "o-")):
        for ax, y in zip(axes, change):
            ax.plot(x, y, style, markersize=3.8, label=name)
    for ax in axes:
        ax.set(xlabel=r"Distance ahead of launch $(2-r/R_\star)$", xlim=(-.002, .085))
        dbfplot.format_axis(ax.xaxis, "decimal", ticks=[0., .02, .04, .06, .08])
    axes[0].set_ylabel("Change in stellar dispersion [%]")
    axes[1].set_ylabel("Change in gas temperature [%]")
    axes[0].legend(loc="upper right")
    dbfplot.savefig(fig, path, profile="paper", strict=True)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, choices=(256, 512, 1024, 2048), default=256)
    parser.add_argument("--figure", help="Save PDF and PNG to this stem (requires dbfplot)")
    args = parser.parse_args()
    curves = {}
    print("Percent changes in the last cell upstream of cloud launch")
    print("                       Dispersion   Temperature")
    for memory, name in ((False, "Diffusion"), (True, "Flux relaxation")):
        curves[name] = response(wind(args.cells, memory, True), wind(args.cells, memory, False))
        dispersion, temperature = curves[name][1][:, -1]
        print(f"{name:20} {dispersion:12.4f} {temperature:13.4f}")
    if args.figure:
        figure(args.figure, curves)
