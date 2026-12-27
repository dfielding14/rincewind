"""Shared solver options and output handling for both wind commands."""

from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

from .checkpoint import atomic
from .clouds import Clouds, builtin, builtin_names
from .turbulence import Turbulence, model_for

TURBULENT_OPTIONS = {
    "rt_scale": "Rayleigh–Taylor filter width in ln(radius), zero for local gradients",
    "length_growth": "Eddy length growth per unit turbulent speed, zero for the inferred length",
    "length_min": "Minimum evolved eddy length / radius (default 0.003, requires --length-growth)",
    "length_max": "Maximum evolved eddy length / radius (default 0.3, requires --length-growth)",
    "entrainment": "Radiative entrainment coefficient, zero for the original heat link",
}


def common_options(parser):
    """Shared CLI options for the dimensional and scaled wind sources."""
    mesh = parser.add_argument_group("mesh and time integration")
    mesh.add_argument("--n", type=int, help="Number of radial cells (default 256)")
    mesh.add_argument("--fixed", action="store_true", help="Use a stationary reference grid")
    mesh.add_argument("--end", type=float, help="Final simulation time (default 1)")
    mesh.add_argument("--cfl", type=float, help="Fraction of a cell crossing time per step (default 0.35)")
    mesh.add_argument("--shell-cells", type=float,
                      help="Target cells per cold shell width with --turbulence, without --field-cells")
    mesh.add_argument("--outer-contact", action="store_true",
                      help="Track a detached outer cold edge in the diffuse gas with --shell-cells")
    mesh.add_argument("--inner-contact", action="store_true",
                      help="Fit both cold edges on a spherical single-phase mesh with --outer-contact")
    mesh.add_argument("--material-shell", action="store_true",
                      help="Follow the cooling gas on a spherical single-phase shell mesh (experimental)")
    mesh.add_argument("--inflow-cells", type=float, help="Target cells per inflow cooling length at the cutoff")
    mesh.add_argument("--field-cells", type=float,
                      help="Target cells per Field length at the cold edge during launch (off by default)")
    mesh.add_argument("--cooling-cells", type=float,
                      help="Cells per local cooling length through the shocked layer with --field-cells (default 16)")
    mesh.add_argument("--precursor-cells", type=int,
                      help="Cells per thermal precursor length around a detached shock with --field-cells "
                           "and pure --diffusivity (default 0, maximum n//32)")

    heat = parser.add_argument_group("heat conduction")
    heat.add_argument("--conductivity", type=float, help="Constant thermal conductivity in code units")
    heat.add_argument("--diffusivity", type=float, help="El-Badry D in kappa_mix = rho D")
    heat.add_argument("--spitzer", type=float, help="Coefficient of T^(5/2) in code units")
    heat.add_argument("--saturation", type=float, nargs="?", const=.3,
                      help="Limit only Spitzer heat flux to 5 phi rho T^(3/2), optional phi (default 0.3)")

    turb = parser.add_argument_group("turbulent transport")
    turb.add_argument("--turbulence", action="store_true",
                      help="Evolve turbulent mixing inside the wind shocks (replaces --diffusivity)")
    for key, description in TURBULENT_OPTIONS.items():
        turb.add_argument("--"+key.replace("_", "-"), type=float, help=description)

    cloud = parser.add_argument_group("cold clouds")
    cloud.add_argument("--clouds", nargs=4, type=float, metavar=("MDOT", "VELOCITY", "MASS", "TEMPERATURE"),
                       help="Inject clouds in code units (absolute mass rate, launch speed, "
                            "individual mass, fixed P/rho)")
    cloud.add_argument("--cloud-areas", nargs=2, type=float, metavar=("F_COOL", "F_MIX"),
                       help="Condensation and shredding area factors for --clouds "
                            "(default 2 2, use 0 2 for shredding and drag only)")
    cloud.add_argument("--cloud-law", choices=builtin_names("law"),
                       help="Cloud mass and drag prescription (default fb22)")
    cloud.add_argument("--cloud-params", metavar="JSON", help="JSON object of parameters for --cloud-law")
    cloud.add_argument("--cloud-population", choices=builtin_names("population"),
                       help="Cloud number prescription (default fixed)")
    cloud.add_argument("--population-params", metavar="JSON",
                       help="JSON object of parameters for --cloud-population")

    archive = parser.add_argument_group("diagnostics and output")
    archive.add_argument("--face-budgets", action="store_true",
                         help="Save cumulative boundary fluxes for winds or controls, including the inner sink")
    archive.add_argument("--moving-budgets", action="store_true",
                         help="Integrate mass and energy across hot-wind, shell and contact boundaries")
    archive.add_argument("--frames", type=int, help="Number of output intervals")
    archive.add_argument("--out", required=True, type=Path, help="Output archive (.npz)")
    archive.add_argument("--history", action="store_true", help="Save accepted steps alongside the archive (.hst)")
    archive.add_argument("--overwrite", action="store_true", help="Allow replacing the requested outputs")


def run_and_save(parser, solve, args, *, table=None):
    """Check both paths before starting an expensive solve or opening a history."""
    options = {key: args.pop(key) for key in TURBULENT_OPTIONS if key in args}
    if options:
        if not args.get("turbulence"):
            parser.error("Turbulent closure coefficients require --turbulence")
        if {"length_min", "length_max"} & options.keys() and not options.get("length_growth"):
            parser.error("Eddy length bounds require positive --length-growth")
        try:
            args["turbulence"] = model_for(Turbulence(**options))
        except ValueError as error:
            parser.error(str(error))
    path = args.pop("out")
    if path.suffix != ".npz":
        path = Path(str(path)+".npz")
    history = path.with_suffix(".hst") if args.pop("history", False) else None
    overwrite = args.pop("overwrite", False)
    if args.get("checkpoint") is not None:
        if history is not None:
            parser.error("--history cannot be combined with --checkpoint")
        if path.parent.resolve() == Path(args["checkpoint"]).resolve():
            parser.error("Keep the final archive outside the checkpoint directory")
    areas = args.pop("cloud_areas", None)
    options = {}
    for kind, key in (("law", "cloud_params"), ("population", "population_params")):
        name, params = args.pop("cloud_"+kind, None), args.pop(key, None)
        if params is not None and name is None:
            parser.error(f"--{key.replace('_', '-')} requires --cloud-{kind}")
        if name is not None:
            if args.get("clouds") is None:
                parser.error(f"--cloud-{kind} requires --clouds")
            try:
                params = json.loads(params) if params is not None else {}
                if not isinstance(params, dict):
                    raise ValueError("Require a JSON object of parameter names and values")
                options[kind] = builtin(kind, name, params)
            except (TypeError, ValueError) as exc:
                parser.error(f"--cloud-{kind} {name} received invalid parameters. {exc}")
    if args.get("clouds") is not None:
        if history or args.get("parcel_edges") is not None:
            parser.error("--clouds cannot be combined with --history or --parcels")
        factors = {} if areas is None else dict(f_cool=areas[0], f_mix=areas[1])
        try:
            args["clouds"] = Clouds(*args["clouds"], **factors, **options)
        except ValueError as exc:
            parser.error(str(exc))
    elif areas is not None:
        parser.error("--cloud-areas requires --clouds")
    for target in (path, history):
        if target is None:
            continue
        if target.is_symlink() or (target.exists() and not target.is_file()):
            parser.error(f"Expected a regular output file at {target}")
        if table and target.exists() and target.samefile(table):
            parser.error("Choose an output name that preserves the cooling table")
        if target.exists() and not overwrite:
            parser.error(f"{target} already exists. Choose another --out or pass --overwrite.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with (history.open("wb" if overwrite else "xb") if history else nullcontext()) as stream:
        result = solve(**args, history=stream)
    with atomic(path, overwrite) as archive:
        np.savez_compressed(archive, **result)
    return path, result
