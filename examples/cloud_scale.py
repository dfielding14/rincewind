"""Can two winds with the same cold column absorb different amounts of light?"""

import argparse

import numpy as np

from rincewind import radiation as rad
from rincewind.absorption import SI_II_1260, absorption
from rincewind.bubble import bubble
from rincewind.clouds import Clouds
from rincewind.geometry import Flared
from rincewind.observables import Units
from rincewind.radiation.axis import axis_transmission, hydrogen_floor


def wind(a, n, tube):
    # Change the radius at fixed cold mass supply. Change the drag and
    # mixing coefficients with it so that forces and mass transfers match.
    model = Clouds(mdot=.2, velocity=.3, mass=1.e-5*a**3, temperature=.5*10**-1.5,
                   c_drag=.5*a, f_turb=.1*a)
    return bubble(.1, 50., 5., n=n, end=1., frames=40, geometry=tube,
                  clouds=model, turbulence=True, moving_budgets=True)


def observe(run, spherical):
    units = Units(length_kpc=.5, velocity_kms=100., mass_msun=1.e7)
    X = 1/1.4    # one helium atom per ten hydrogen atoms
    line = absorption(run, np.arange(-500., 202., 2.), units=units, view="axis",
                      line=SI_II_1260, ion_per_h=3.2e-6, X=X, mu=.61,
                      b_turb_kms=10., sigma_cl_kms=30., sigma_inst_kms=15.)
    print(f'  Cold mass {run["cold_U"][-1, :, 0].sum()*units.mass_msun:.3g} solar masses')
    print(f'  Maximum sampled cloud volume fraction {run["cloud_filling"].max():.3g}')
    print(f'  Central hydrogen column {line["nh"]:.3g} cm^-2')
    print(f'  Central covering {line["covering"]:.1%}')
    print(f'  Si II 1260 equivalent width {1000*line["ew_angstrom"]:.1f} mÅ')

    bins = rad.groups(4)
    stars = rad.blackbody(bins, 4.e4, 1.e53)
    gas = units.to_radiation(X=X, mu=.61)
    beam = axis_transmission(run, gas, bins, stars, ionization="hydrogen")
    through = beam["transmitted_per_sr"].sum()/beam["emitted_per_sr"].sum()
    floor = hydrogen_floor(run, gas, bins, stars)
    print(f"  Axial transmission from a central source {through:.1%} (at least {floor:.1%})")

    if spherical:
        light = rad.hydrogen_transport(run, gas, bins, stars, mixing=rad.free_free, distributed=True)
        escape = light["escaped"][0].sum()/light["emitted"][0].sum()
        print(f"  Ionizing photons escaping from distributed stars {escape:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64, help="Number of radial cells")
    parser.add_argument("--tube", action="store_true", help="Use a flared tube and axial view only")
    args = parser.parse_args()
    tube = Flared(R=1., scale=1.5) if args.tube else None
    for a in (1., .125):
        print(f"Radius factor {a:g}")
        run = wind(a, args.n, tube)
        observe(run, spherical=tube is None)


if __name__ == "__main__":
    main()
