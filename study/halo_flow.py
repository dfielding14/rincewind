"""Matched, source-free halo inflows. Run python -m study.halo_flow --help."""

import argparse
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
from scipy.special import erf

from rincewind import radhydro
from rincewind.radhydro import charge, coupling, gas
from .halo_scales import Halo, MSUN, YEAR, cosmic_age, redshift_at, scaled_plasma
from .halo_potential import NFWStars

CASES = ("adiabatic", "cie", "dark", "self", "uvb", "both", "pie")
CLOCKS = (0., .01, .1, .25, .5, 1., 2., 3., 5., 8., 10.)


def halo_grid(inner, sonic, outer, cells):
    """Logarithmic outside Rs, with extra resolution near the cooling layer."""
    if not 0. < inner < sonic < outer < np.inf or cells < 2:
        raise ValueError("Need at least two cells and 0 < inner < sonic < outer")
    x = np.geomspace(inner/sonic, outer/sonic, 32769)
    # dx per cell is almost constant at x < 0.5 and grows as x at large x.
    weight = np.log(x + .03) + 1.8*erf((x - .36)/.28)
    edges = sonic*np.interp(np.linspace(weight[0], weight[-1], cells+1), weight, x)
    edges[0], edges[-1] = inner, outer
    return edges


def core_annuli(edge, radius, outside, per_shell=1):
    """Place rays tangent to every gas shell inside radius. Use cgs radii.

    An optically thick core can obscure an entire sky annulus even if
    just a corner of it overlaps the core. Put an annulus boundary at
    each possible front in the resolved gas. Subdivide to test convergence.
    """
    edge = np.asarray(edge, float)
    if (edge.ndim != 1 or edge.size < 3 or not np.isfinite(edge).all()
            or edge[0] <= 0. or not np.all(np.diff(edge) > 0.)):
        raise ValueError("Expected increasing, positive halo cell edges")
    if not edge[1] <= radius < edge[-1]:
        raise ValueError("The aligned region must include a shell and end inside the halo")
    for count in (outside, per_shell):
        if not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError("Annulus counts must be positive integers")

    core = edge[edge <= radius]
    cavity = np.linspace(0., edge[0], 4*per_shell, endpoint=False)
    fraction = np.arange(per_shell) / per_shell
    resolved = core[:-1, None] + np.diff(core)[:, None]*fraction
    halo = np.geomspace(core[-1], edge[-1], outside+1)
    return np.r_[cavity, resolved.ravel(), halo]


def incident_history(archive, energy, redshift):
    """Read the requested epoch and all later spectra, in order of increasing age."""
    with np.load(archive) as data:
        if not np.array_equal(energy, data["energy"]):
            raise ValueError("The background needs the same photon groups as the plasma")
        z, spectra = data["redshift"], data["background"]
    if z.ndim != 1 or spectra.shape != (len(z), len(energy)):
        raise ValueError("Need one spectrum per redshift")
    order = np.argsort(z)[::-1]
    index = np.flatnonzero(np.isclose(z[order], redshift, rtol=0., atol=1.e-9))
    if len(index) != 1:
        raise ValueError("Need one spectrum at the requested background redshift")
    rows = order[index[0]:]
    return z[rows], spectra[rows]


def incident(archive, energy, redshift):
    """Read one redshift in a grouped photon archive [cm^-2 s^-1 sr^-1]."""
    _, spectra = incident_history(archive, energy, redshift)
    return spectra[0]


def preilluminate(wind, state):
    """Balance initial ions with the attenuated sky at fixed density and pressure."""
    p = wind.inputs
    q = wind.profile(state)
    opt = replace(wind.options, mode="pie", self_light=False)
    light = jax.jit(coupling.illuminated, static_argnames="options")
    y, field, error, _ = light(
        p.grid, p.plasma, p.chords, opt, q["density"], q["pressure"], q["fractions"],
        state.flux, 1., np.zeros_like(p.background), p.background)
    if not error <= opt.field_tol:
        raise ValueError("Could not equilibrate the initial gas with the attenuated sky")
    _, T = charge.thermal(p.plasma, q["density"], q["pressure"], y)
    return wind.initial(q["nH"], T, q["velocity"], ions=y)._replace(flux=field.flux)


def build(halo, plasma, sonic_ratio, case, *, background=None, cells=256,
          annuli=32, cut=.05, refine=1., floor=1000., initial="cie", gravity=None,
          sky_redshifts=None, align_rays=None, rays_per_shell=1):
    """Return Wind, initial State, and cgs metadata. All mechanical sources vanish.

    sonic_ratio = Rs/R200c and cut = inner/Rs. The main experiments start
    with identical CIE charges and identical CIE supply at the outer edge.
    initial='supply' equilibrates just the entering ions with the unattenuated
    sky. initial='sky' also preilluminates the shells at fixed gas pressure.
    Optionally use NFWStars(halo, ...) for both the initial and evolving gas.
    With sky_redshifts, supply one spectrum per epoch in decreasing redshift.
    The potential and the incoming charges stay fixed as the background changes.
    With align_rays (units of initial Rs), annuli counts only the outer grid.
    The inner grid adds rays_per_shell annuli per shell and four times that
    many across the central cavity. This leaves the gas mesh unchanged.
    """
    sky = case in ("uvb", "both", "pie")
    local = case in ("self", "both", "pie")
    if case not in CASES or initial not in ("cie", "supply", "sky"):
        raise ValueError("Unknown case or initial ion prescription")
    if sky != (background is not None) or (initial != "cie" and not sky):
        raise ValueError("Supply a background only for uvb, both or pie")
    ages, first = 0., background
    if sky_redshifts is not None:
        z = np.asarray(sky_redshifts, float)
        if z.ndim != 1 or z.size < 2 or not np.all(np.diff(z) < 0.):
            raise ValueError("An evolving sky needs at least two decreasing redshifts")
        if not sky or np.shape(background) != (len(z), len(plasma.photon)):
            raise ValueError("Supply one background spectrum per epoch")
        ages = cosmic_age(z) - cosmic_age(z[0])
        first = background[0]
    if not 1. <= refine < np.inf:
        raise ValueError("Step refinement factor must be at least one")
    if gravity is not None and (not isinstance(gravity, NFWStars) or gravity.halo != halo):
        raise ValueError("Supply NFWStars for the same halo")
    outer, vc = halo.r200, halo.v200
    rs = sonic_ratio*outer
    inner = cut*rs
    edge = halo_grid(inner, rs, outer, cells)
    if align_rays is None and rays_per_shell != 1:
        raise ValueError("Specify align_rays to use rays_per_shell")
    if not (sky or local):
        rays = [0., outer]
    elif align_rays is None:
        rays = np.r_[0., halo_grid(inner, rs, outer, annuli-1)]
    else:
        rays = core_annuli(edge, align_rays*rs, annuli, rays_per_shell)
    profile, mdot = radhydro.cooling_flow(inner, outer, vc, rs, plasma, gravity=gravity)
    potential = halo.potential if gravity is None else gravity.potential
    reservoir = profile
    if initial != "cie":
        rho, _, pressure = profile(outer)
        rates = charge.photo(plasma, 4*np.pi*np.broadcast_to(first, (1, len(plasma.photon))))
        neutral = np.asarray(charge.neutral(plasma), float)[None]
        y, error = jax.jit(charge.at_pressure)(
            plasma, np.array([rho]), np.array([pressure]), neutral, rates)
        if not error <= 1.e-8:
            raise ValueError("Could not equilibrate the incoming ions with the sky")
        reservoir = radhydro.Reservoir(profile(inner), profile(outer), y[0])
    mode = "cie" if case in ("adiabatic", "cie") else "pie" if case == "pie" else "nei"
    curve = ([1., 1.e10], [0., 0.]) if case == "adiabatic" else None
    if case == "adiabatic":
        floor = 0.
    wind = radhydro.Wind(
        edge, rs, plasma, mode=mode, cie_curve=curve, self_light=local,
        age=ages, background=background if sky else 0., potential=potential,
        reservoir=reservoir, annuli=rays, temperature_floor=floor,
        cfl=.4/refine, change=.1/refine)
    state = wind.initial_flow(profile)
    if initial == "sky":
        state = preilluminate(wind, state)
    metadata = dict(mdot=mdot, rs=rs, r200=outer, v200=vc, redshift=halo.redshift,
                    mass_msun=halo.mass_msun, mode=case, edge=edge, annuli=rays,
                    inner=profile(inner), outer=profile(outer), floor=floor, refine=refine,
                    initial=initial, background=wind.inputs.background)
    if sky_redshifts is not None:
        metadata.update(sky_redshifts=z, sky_redshift=z[0])
    if gravity is not None:
        metadata.update(concentration=gravity.concentration,
                        stellar_fraction=gravity.stellar_fraction,
                        half_mass_ratio=gravity.half_mass_ratio)
    return wind, state, metadata


def snapshot(wind, state, metadata):
    """Portable cgs arrays, including full ion fractions and cumulative budgets."""
    grid = wind.grid(state)
    result = dict(metadata, **wind.profile(state))
    if "sky_redshifts" in metadata:
        age = cosmic_age(metadata["sky_redshifts"][0]) + float(state.time)
        result.update(sky_redshift=redshift_at(age), background=wind.background(state.time))
        if float(state.time) == 0.:
            # Keep the full forcing once, even for identical spectra.
            p = wind.inputs
            result["sky_ages"] = p.history[0]
            spectra = p.background if p.background_table is None else p.background_table
            result["sky_spectra"] = np.broadcast_to(spectra, (len(p.history[0]), len(p.background)))
    flow, _ = jax.jit(gas.fluxes)(grid, state.U, wind.inputs.reservoir)
    result.update(volume=grid.volume, phi=grid.phi, flow=flow, time=state.time,
                  tau=state.time*metadata["v200"]/metadata["rs"],
                  steps=state.steps, sweeps=state.sweeps, rejected=state.rejected)
    for key in ("initial", "source", "boundary", "out", "energy", "photons", "floor_heat"):
        result["budget_"+key] = getattr(state, key)
    for key, value in wind.residuals(state).items():
        result["residual_"+key] = value
    return jax.device_get(result)


def run(wind, state, metadata, directory, clocks=CLOCKS):
    """Advance through clocks in units of initial Rs/V200c. Write to a new directory."""
    times = np.asarray(clocks, float)
    if (times.ndim != 1 or not times.size or times[0] != 0. or
            not np.isfinite(times).all() or not np.all(np.diff(times) > 0.)):
        raise ValueError("Use strictly increasing finite times starting at zero")
    if "sky_redshifts" in metadata:
        end = times[-1]*metadata["rs"]/metadata["v200"]
        # Elapsed times are differences of cosmic ages.
        tolerance = 8*np.spacing(cosmic_age(metadata["sky_redshifts"][-1]))
        if end > float(wind.inputs.history[0][-1]) + tolerance:
            raise ValueError("Background history ends too soon. Include a lower redshift.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for tau in times:
        if tau:
            state = wind.advance(state, tau*metadata["rs"]/metadata["v200"], limit=500000)
        d = snapshot(wind, state, metadata)
        np.savez_compressed(directory/f"{tau:.12g}.npz", **d)
        wind.save(state, directory/"checkpoint.npz")
        print(f"{tau:g} Rs/V200c   {d['steps']} steps   "
              f"sink / initial supply = {-d['flow'][0, 0]/d['mdot']:.4f}", flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="atomic archive, e.g. allpaper.npz")
    parser.add_argument("directory", type=Path, help="new output directory")
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--mass", type=float, default=1.e12, help="M200c [solar masses]")
    parser.add_argument("--redshift", type=float, default=0.)
    parser.add_argument("--metallicity", type=float, default=.3, help="metal/H in solar units")
    parser.add_argument("--sonic", type=float, default=.01, help="initial Rs/R200c")
    parser.add_argument("--cut", type=float, default=.05, help="r_inner/Rs")
    parser.add_argument("--nfw", type=float, metavar="C", help="use an NFW halo of concentration C")
    parser.add_argument("--stellar-fraction", type=float, help="stellar mass / M200c for --nfw (default 0)")
    parser.add_argument("--stellar-radius", type=float, help="3D stellar half-mass radius / R200c (default .015)")
    parser.add_argument("--sky", type=Path, help="grouped archive, e.g. fg20.npz")
    parser.add_argument("--sky-redshift", type=float, help="override redshift for the UVB only")
    parser.add_argument("--evolve-sky", action="store_true",
                        help="interpolate the sky spectra in cosmic time, keeping the halo fixed")
    parser.add_argument("--initial", choices=("cie", "supply", "sky"), default="cie")
    parser.add_argument("--cells", type=int, default=256)
    parser.add_argument("--annuli", type=int, default=32,
                        help="number of sky annuli, outside the aligned region if selected")
    parser.add_argument("--align-rays", type=float, metavar="R",
                        help="align inner sky annuli with gas shell faces out to R times Rs")
    parser.add_argument("--rays-per-shell", type=int, default=1,
                        help="number of annuli per aligned shell")
    parser.add_argument("--refine", type=float, default=1., help="divide CFL and thermal step limits")
    parser.add_argument("--floor", type=float, default=1000., help="evolution temperature floor [K]")
    parser.add_argument("--clocks", nargs="+", type=float, default=CLOCKS)
    args = parser.parse_args()
    if args.evolve_sky and not args.sky:
        parser.error("--evolve-sky needs a --sky archive")
    halo = Halo(args.mass, args.redshift)
    gravity = None
    if args.nfw is not None:
        gravity = NFWStars(halo, concentration=args.nfw,
                           stellar_fraction=0. if args.stellar_fraction is None else args.stellar_fraction,
                           half_mass_ratio=.015 if args.stellar_radius is None else args.stellar_radius)
    elif args.stellar_fraction is not None or args.stellar_radius is not None:
        parser.error("stellar gravity options require --nfw")
    z = args.redshift if args.sky_redshift is None else args.sky_redshift
    with np.load(args.table) as data:
        net = scaled_plasma(data, args.metallicity)
        epochs = None
        if args.evolve_sky:
            epochs, bg = incident_history(args.sky, data["energy"], z)
        else:
            bg = incident(args.sky, data["energy"], z) if args.sky else None
    wind, state, meta = build(
        halo, net, args.sonic, args.case, background=bg, cells=args.cells,
        cut=args.cut, annuli=args.annuli, refine=args.refine, floor=args.floor,
        initial=args.initial, gravity=gravity, sky_redshifts=epochs,
        align_rays=args.align_rays, rays_per_shell=args.rays_per_shell)
    meta.update(metallicity=args.metallicity, sky_model=args.sky.stem if args.sky else "",
                sky_redshift=z if args.sky else -1.)
    print(f"Initial supply = {meta['mdot']*YEAR/MSUN:.5g} solar masses per year")
    run(wind, state, meta, args.directory, args.clocks)


if __name__ == "__main__":
    main()
