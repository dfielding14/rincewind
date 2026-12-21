"""One cooling-flow wind in units R_star = v_circ = Lambda(T_vir) = 1."""

import argparse
from pathlib import Path

import numpy as np

from .inflow import sonic_flow
from .physics import Cooling
from .wind import numerical_options, simulate


def bubble(sonic, energy, speed, *, fp=0., alpha=-2/3, parcel_edges=None, **options):
    """Specify S, wind power in units of Mdot_cf v_circ^2, and v_w/v_circ.

    The input fp is the fraction of wind speed supplied as direct momentum.
    Set energy to zero for a matched inflow control. Pass mesh, transport and
    output options through to simulate().
    Give parcel_edges in units of Mdot_cf R_star / v_circ.
    """
    if not (0 <= energy < np.inf and 0 < speed < np.inf and 0 <= fp <= 1):
        raise ValueError("Require nonnegative power, positive speed and 0 <= fp <= 1")
    rin, rout, tvir = .05, 100., .5
    cooling = Cooling.power_law(tvir**(-alpha), alpha, tvir*10**-1.5)
    _, _, accretion = sonic_flow(rin, rout, 1., sonic, cooling)
    power = energy*accretion
    mdot = 2*power/speed**2
    pdot = fp*np.sqrt(2*mdot*power)
    if parcel_edges is not None:
        options["parcel_edges"] = np.asarray(parcel_edges)*accretion
    run = simulate(mdot, pdot, power, sonic=sonic, vc=1., rin=rin, rsrc=1., rout=rout,
                   cooling=cooling, **options)
    return dict(energy=energy, speed=speed, fp=fp, alpha=alpha, **run)


def compare(wind, control):
    """Excess losses and radial momentum of ambient gas remaining on the grid."""
    keys = ("sonic", "cooling", "conductivity", "diffusivity", "spitzer", "saturation", "t")
    if np.any(control["injection"]) or any(not np.array_equal(wind[k], control[k]) for k in keys):
        raise ValueError("Use a wind-off run with matching inflow, transport and output times")

    def ambient_momentum(run):
        mass, momentum, _, wind_mass = run["U"].transpose(2, 0, 1)
        return (momentum * (1 - wind_mass/mass)).sum(axis=1)

    # Different meshes can have slightly different quadratures at t = 0.
    dp = ambient_momentum(wind) - ambient_momentum(control)
    return wind["radiated"] - control["radiated"], dp - dp[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("sonic", type=float, help="R_sonic / R_star")
    parser.add_argument("energy", type=float, help="Wind power / (Mdot_cf v_circ^2)")
    parser.add_argument("speed", type=float, help="Wind speed / v_circ")
    parser.add_argument("--fp", type=float, help="Fraction of wind speed directly injected (default 0)")
    parser.add_argument("--alpha", type=float, help="Cooling slope (default -2/3)")
    parser.add_argument("--parcels", nargs=2, metavar=("COUNT", "MAX_MASS"),
                        help="Equal mass bins from zero to MAX_MASS in units of Mdot_cf R_star/v_circ")
    numerical_options(parser)
    parser.add_argument("--out", required=True, type=Path, help="Output archive (.npz)")
    args = vars(parser.parse_args())
    if "parcels" in args:
        count, limit = args.pop("parcels")
        args["parcel_edges"] = np.linspace(0., float(limit), int(count)+1)
    path = args.pop("out")
    if path.suffix != ".npz":
        path = Path(str(path)+".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    run = bubble(**args)
    np.savez_compressed(path, **run)
    print(path, "Mdot_cf", run["inflow"], "final contact", run["contact"][-1],
          "radiated", run["radiated"][-1], "seconds", run["seconds"])
