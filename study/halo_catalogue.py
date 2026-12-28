"""Summarize halo_flow snapshots. Run python -m study.halo_catalogue --help."""

import argparse
from contextlib import ExitStack
import csv
import gzip
from pathlib import Path

import numpy as np

from rincewind import radial
from rincewind.radiation.atoms import EV
from .halo_observe import covering_bounds, observe
from .halo_scales import KPC, MSUN, YEAR, scaled_plasma

# Atomic number and charge (the spectroscopic stage is charge + 1).
IONS = dict(HI=(1, 0), HeII=(2, 1), CII=(6, 1), CIII=(6, 2), CIV=(6, 3),
            NV=(7, 4), OI=(8, 0), OII=(8, 1), OIII=(8, 2), OIV=(8, 3),
            OV=(8, 4), OVI=(8, 5), OVII=(8, 6), OVIII=(8, 7), OIX=(8, 8),
            NeVIII=(10, 7), MgII=(12, 1), SiII=(14, 1), SiIII=(14, 2), SiIV=(14, 3))


def sightlines(rs, outer, inner):
    """Cover the halo, the cooling layer and several physical separations."""
    b = np.r_[0., inner, outer*np.geomspace(.001, .99, 41),
              outer*np.array([.01, .1, .5]), rs*np.array([.1, .2, .3, .4, .5, 1., 2.]),
              KPC*np.array([50., 100., 150.])]
    b = np.sort(b[b < outer])
    return b[np.r_[True, np.diff(b) > 1.e-12*b[1:]]]


def catalogue(snapshot, plasma):
    """Return tables of evolution, columns, shell powers and group powers.

    Supply the arrays in one halo_flow snapshot and its scaled plasma.
    Powers are instantaneous [erg/s]. Columns include both sides of the
    halo [cm^-2]. The O VI disk mean counts all ions within R200c.
    Coverage uses a fixed aperture and threshold (Tchernyshyov et al.
    2023, https://arxiv.org/abs/2211.06436). It counts only modeled gas.
    """
    s = snapshot
    rs, R, mode = s["rs"], s["r200"], str(s["mode"])
    edge = s["edge"]
    if edge[-1] != R:
        raise ValueError("This catalogue expects gas truncated at R200c")
    b = sightlines(rs, R, edge[0])
    number = s["density"][:, None] * s["fractions"] * np.asarray(plasma.weight)
    obs = observe(edge, number, s["temperature"], s["ne"], plasma, s["background"], b,
                  annuli=s["annuli"], self_light=mode in ("self", "both", "pie"))
    index = {ion: i for i, ion in enumerate(zip(obs["ion_Z"], obs["ion_charge"]))}
    if (8, 5) not in index:
        raise ValueError("The halo catalogue needs an oxygen plasma")
    columns = dict(b_kpc=b/KPC, b_over_r200=b/R, b_over_rs=b/rs)
    columns["H"] = obs["column"][:, obs["ion_Z"] == 1].sum(axis=1)
    columns["O"] = obs["column"][:, obs["ion_Z"] == 8].sum(axis=1)
    for name, ion in IONS.items():
        if ion in index:
            columns[name] = obs["column"][:, index[ion]]

    ovi = number[:, index[8, 5]]
    n_ovi = float(s["volume"] @ ovi)
    n_outer = float(radial.volumes(np.maximum(edge, .8*R)) @ ovi)
    low, high = covering_bounds(edge, ovi, 10**14.3, 150*KPC)
    summary = {key: s[key] for key in (
        "mass_msun", "redshift", "metallicity", "mode", "initial", "sky_model",
        "sky_redshift", "refine", "floor", "steps",
    )}
    summary.update(
        concentration=s.get("concentration", np.nan),
        stellar_fraction=s.get("stellar_fraction", np.nan),
        half_mass_ratio=s.get("half_mass_ratio", np.nan),
        cells=len(ovi), annuli=len(s["annuli"])-1, time_myr=s["time"]/(1.e6*YEAR),
        r200_kpc=R/KPC, rs_kpc=rs/KPC, rs_over_r200=rs/R, cut=edge[0]/rs,
        mdot_msun_yr=s["mdot"]*YEAR/MSUN,
        sink_over_supply=-s["flow"][0, 0]/s["mdot"],
        integrated_sink_msun=s["budget_boundary"][0, 0]/MSUN,
        gas_mass_msun=s["volume"] @ s["density"]/MSUN,
        floor_heat_erg=s["budget_floor_heat"],
        OVI_mean=n_ovi/(np.pi*R**2),
        OVI_outer_fraction=n_outer/n_ovi if n_ovi else np.nan,
        OVI_cover150_low=low, OVI_cover150_high=high,
        plasma_bolometric_erg_s=obs["intrinsic_bolometric_erg_s"].sum(),
    )
    # The adiabatic control sets all losses to zero. Keep the hypothetical
    # table loss in plasma_bolometric_erg_s alone for comparison.
    active = mode != "adiabatic"
    shells = dict(r_kpc=s["radius"]/KPC, r_over_rs=s["radius"]/rs,
                  r_over_r200=s["radius"]/R, dlnr=np.log(edge[1:]/edge[:-1]))
    groups = dict(energy_ev=obs["photon_erg"]/EV)
    for key in ("intrinsic_bolometric_erg_s", "ungrouped_erg_s"):
        shells[key] = active * obs[key]
        summary[key] = shells[key].sum()
    for key in ("emitted_erg_s", "escaping_erg_s",
                "absorbed_gas_erg_s", "absorbed_background_erg_s"):
        shells[key] = active * obs[key].sum(axis=1)
        groups[key] = active * obs[key].sum(axis=0)
        summary[key] = groups[key].sum()
    for key in ("incident_erg_s", "transmitted_erg_s", "net_erg_s"):
        groups[key] = active * obs[key]
        summary[key] = groups[key].sum()
    summary["net_bolometric_erg_s"] = active * obs["net_bolometric_erg_s"]
    return dict(evolution=summary, columns=columns, shells=shells, groups=groups)


def write_catalogue(table, directories, output):
    """Create four CSV files in a new directory, one case per input directory."""
    if len({path.name for path in directories}) != len(directories):
        raise ValueError("Run names must be distinct")
    output.mkdir(parents=True, exist_ok=False)
    with np.load(table) as data:
        tables = dict(data)
    writers = {}
    previous = None
    with ExitStack() as files:
        for directory in directories:
            frames = [p for p in directory.glob("*.npz") if p.stem != "checkpoint"]
            if not frames:
                raise ValueError(f"No snapshots in {directory}")
            for frame in sorted(frames, key=lambda p: float(p.stem)):
                with np.load(frame) as data:
                    s = dict(data)
                if previous != float(s["metallicity"]):
                    previous = float(s["metallicity"])
                    plasma = scaled_plasma(tables, previous)
                for name, values in catalogue(s, plasma).items():
                    if name not in writers:
                        if name == "evolution":
                            stream = (output/"evolution.csv").open("x", newline="")
                        else:
                            stream = gzip.open(output/(name+".csv.gz"), "xt", newline="")
                        writers[name] = csv.writer(files.enter_context(stream))
                        writers[name].writerow(["run", "tau", *values])
                    rows = zip(*(np.atleast_1d(v) for v in values.values()), strict=True)
                    for row in rows:
                        writers[name].writerow([directory.name, frame.stem, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="atomic archive used for the runs")
    parser.add_argument("output", type=Path, help="new directory for the tables")
    parser.add_argument("runs", nargs="+", type=Path, help="halo_flow run directories")
    args = parser.parse_args()
    write_catalogue(args.table, args.runs, args.output)


if __name__ == "__main__":
    main()
