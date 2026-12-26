"""Shared solver options and output handling for both wind commands."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .checkpoint import atomic
from .turbulence import Turbulence, model_for

TURBULENT_OPTIONS = {
    "rt_scale": "RT filter width in ln(radius), zero for local gradients",
    "length_growth": "Eddy length growth per unit turbulent speed, zero for the inferred length",
    "length_min": "Minimum evolved eddy length / radius (default 0.003, requires --length-growth)",
    "length_max": "Maximum evolved eddy length / radius (default 0.3, requires --length-growth)",
    "entrainment": "Radiative entrainment coefficient, zero for the original heat link",
}


def common_options(parser):
    """Shared CLI options for the dimensional and scaled wind sources."""
    parser.add_argument("--fixed", action="store_true", help="Use a stationary reference grid")
    parser.add_argument("--moving-budgets", action="store_true",
                        help="Integrate mass and energy across hot-wind, shell and contact boundaries")
    for key in ("end", "cfl", "conductivity"):
        parser.add_argument("--"+key, type=float)
    parser.add_argument("--diffusivity", type=float, help="El-Badry D in kappa_mix = rho D")
    parser.add_argument("--turbulence", action="store_true",
                        help="Evolve turbulent mixing inside the wind shocks (replaces --diffusivity)")
    group = parser.add_argument_group("experimental closures with --turbulence")
    for key, description in TURBULENT_OPTIONS.items():
        group.add_argument("--"+key.replace("_", "-"), type=float, help=description)
    parser.add_argument("--shell-cells", type=float,
                        help="Target cells per cold shell width with --turbulence, without --field-cells")
    parser.add_argument("--outer-contact", action="store_true",
                        help="Follow a detached outer cold contact on the --shell-cells mesh (experimental)")
    parser.add_argument("--inner-contact", action="store_true",
                        help="Fit both cold contacts at each hydro stage with --outer-contact (experimental)")
    parser.add_argument("--material-shell", action="store_true",
                        help="Move with swept gas during rapid cooling on the --shell-cells mesh (experimental)")
    parser.add_argument("--spitzer", type=float, help="Coefficient of T^(5/2) in code units")
    parser.add_argument("--saturation", type=float, nargs="?", const=.3,
                        help="Limit only Spitzer heat flux to 5 phi rho T^(3/2), optional phi (default 0.3)")
    parser.add_argument("--inflow-cells", type=float, help="Target cells per inflow cooling length at the cutoff")
    parser.add_argument("--field-cells", type=float, help="Redistribute faces during launch for this many cells per cold-edge Field length (off by default)")
    parser.add_argument("--cooling-cells", type=float,
                        help="Cells per local cooling length through the shocked layer with --field-cells (default 16)")
    parser.add_argument("--precursor-cells", type=int,
                        help="Cells per thermal precursor length around a detached shock with --field-cells "
                             "and pure --diffusivity (default 0, maximum n//32)")
    parser.add_argument("--n", type=int, help="Number of spherical shells")
    parser.add_argument("--frames", type=int, help="Number of output intervals")
    parser.add_argument("--out", required=True, type=Path, help="Output archive (.npz)")
    parser.add_argument("--history", action="store_true", help="Save accepted steps alongside the archive (.hst)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing the requested outputs")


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
