"""One cooling-flow wind in units R_star = v_circ = Lambda(T_vir) = 1."""

import argparse

import numpy as np

from .checkpoint import claim
from .cli import common_options, run_and_save
from .geometry import add_options, describe, from_run, parse_options
from .inflow import sonic_flow
from .physics import Cooling
from .turbulence import Turbulence, model_for
from .wind import simulate

R_star = v_circ = 1.
R_in = .05*R_star
R_t = 100*R_star


def halo_cooling(alpha):
    """Lambda = (T/T_vir)^alpha above the cutoff, with T = P/rho."""
    T_vir = v_circ**2/2
    return Cooling.power_law(T_vir**(-alpha), alpha, 10**(-1.5)*T_vir)


def bubble(sonic, energy, speed, *, fp=0., alpha=-2/3, parcel_edges=None, checkpoint=None,
           geometry=None, _refinement=None, **options):
    """Specify S, wind power in units of Mdot_cf v_circ^2, and v_w/v_circ.

    The input fp is the fraction of wind speed supplied as direct momentum.
    Set energy to zero for a matched inflow control. Pass mesh, transport and
    output options through to simulate().
    Give parcel_edges in units of Mdot_cf R_star / v_circ.
    An optional tube geometry sets the area for both the wind and its inflow.
    With a checkpoint folder, the same call continues a stopped run. To extend one,
    raise end and frames in proportion, so the output interval stays the same.
    """
    if not (0 <= energy < np.inf and 0 < speed < np.inf and 0 <= fp <= 1):
        raise ValueError("Require nonnegative power, positive speed and 0 <= fp <= 1")
    tube = {} if geometry is None else dict(geometry=geometry)
    if geometry is not None and geometry.R != R_star:
        raise ValueError("Set the tube base R to R_star = 1 for bubble()")
    cooling = halo_cooling(alpha)
    _, accretion = sonic_flow(R_in, R_t, v_circ, sonic, cooling, **tube)
    if checkpoint is not None:
        if isinstance(options.get("turbulence"), Turbulence):
            options["turbulence"] = list(model_for(options["turbulence"]).parameters())
        origin = {} if _refinement is None else dict(refined_from=_refinement.origin)
        checkpoint = claim(checkpoint, sonic=sonic, energy=energy, speed=speed, fp=fp, alpha=alpha,
                           parcel_edges=parcel_edges, **describe(geometry), **origin, **options)
    power = energy*accretion
    mdot = 2*power/speed**2
    pdot = fp*np.sqrt(2*mdot*power)
    if parcel_edges is not None:
        options["parcel_edges"] = np.asarray(parcel_edges)*accretion
    run = simulate(mdot, pdot, power, sonic=sonic, vc=v_circ, rin=R_in, rsrc=R_star, rout=R_t,
                   cooling=cooling, checkpoint=checkpoint, _refinement=_refinement, **tube, **options)
    return dict(energy=energy, speed=speed, fp=fp, alpha=alpha, **run)


def compare(wind, control):
    """Excess losses and radial momentum of ambient gas remaining on the grid."""
    if "cold_U" in wind or "cold_U" in control:
        raise ValueError("compare requires single-fluid runs. Use the multiphase budgets for clouds")
    keys = ("sonic", "cooling", "conductivity", "diffusivity", "spitzer", "saturation", "t")
    if (np.any(control["injection"]) or from_run(wind) != from_run(control)
            or not np.array_equal(wind.get("turbulence_names"), control.get("turbulence_names"))
            or not np.array_equal(wind.get("turbulence_parameters"), control.get("turbulence_parameters"))
            or any(not np.array_equal(wind[k], control[k]) for k in keys)):
        raise ValueError("Use a wind-off run with matching inflow, transport, geometry and output times")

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
    parser.add_argument("--checkpoint", metavar="DIR",
                        help="Save the full state here at every output. Repeat the command to continue a stopped run")
    parser.add_argument("--checkpoint-minutes", type=float, metavar="M",
                        help="Also save between outputs, once M minutes have passed since the last save")
    common_options(parser)
    add_options(parser)
    args = vars(parser.parse_args())
    parse_options(args, R_star)
    if "parcels" in args:
        count, limit = args.pop("parcels")
        args["parcel_edges"] = np.linspace(0., float(limit), int(count)+1)
    path, run = run_and_save(parser, bubble, args)
    print(path, "Mdot_cf", run["inflow"], "final contact", run["contact"][-1],
          "radiated", run["radiated"][-1], "seconds", run["seconds"])
