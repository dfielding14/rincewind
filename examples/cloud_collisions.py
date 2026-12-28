"""Follow two counterstreaming populations of hydrogen clouds in cgs units."""

import argparse

import numpy as np

from rincewind import radhydro as rh
from rincewind.clouds import Clouds, Sizes
from rincewind.population import Sectional


def encounter(efficiency=.5, response=None, viscosity=None):
    """Disable drag, exchange and decay to isolate merger stirring."""
    R, mass, speed = 3.e18, 1.e29, 3.e6
    # Each mass has two velocity intervals. A stationary product lies
    # inside the upper interval, away from its edge.
    sizes = Sizes([mass, 2.*mass], [1., 0.]).resolve_velocity([-.5*speed])
    clouds = Clouds(0., 0., sizes, 8.e11, population=Sectional(stick_probability=1.),
                    f_mix=0., f_cool=0., c_drag=0.)
    internal = rh.CloudTurbulence(collision=efficiency, drag=0., decay=0.)
    volume = None if viscosity is None else rh.Displacement(viscosity)
    model = rh.Medium(clouds=clouds, internal=internal, response=response, displacement=volume)
    wind = rh.Wind([0., R, 2.*R], R, rh.hydrogen(), medium=model, self_light=False)
    seed = rh.CloudSeed([[1.e-24], [1.e-24], [0.], [0.]], [[-speed], [speed], [0.], [0.]])
    start = wind.initial(.2, 2.e6, clouds=seed)
    end = wind.advance(start, 1.e8)
    return wind, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efficiency", type=float, default=.5, help="fraction of merger loss retained")
    pressure = parser.add_mutually_exclusive_group()
    pressure.add_argument("--response", type=float, help="pressure adjustment time in sound crossings")
    pressure.add_argument("--viscosity", type=float, help="occupied volumes with this viscosity [cm²/s]")
    args = parser.parse_args()
    w, s = encounter(args.efficiency, args.response, args.viscosity)
    q, t = w.phases(s), w.transfers(s)
    gross = t["internal_collision"]+t["collision_loss"]
    # Phases include the diffuse gas in column 0. Cloud dispersion omits it.
    masses = q["mass"][:, 3:]
    variance = np.average(q["cloud_dispersion"][:, 2:]**2, weights=masses)
    print(f'Mergers                         {t["mergers"]:.6g}')
    print(f'Resolved energy per merger       {gross/t["mergers"]:.6g} erg')
    print(f'Prompt collision loss            {t["collision_loss"]:.6g} erg')
    print(f'Driving by collisions            {t["internal_collision"]:.6g} erg')
    print(f'Work on internal motions         {t["internal_work"]:.6g} erg')
    print(f'Numerical projection loss        {t["projection_loss"]:.6g} erg')
    if args.viscosity is not None:
        print(f'Viscous heating                  {t["viscous_heat"].sum():.6g} erg')
    print(f'Product dispersion (1D rms)      {1.e-5*np.sqrt(variance):.5f} km/s')
    print(f'Energy residual / initial energy {w.residuals(s)["energy"]/s.initial[2]:+.2g}')


if __name__ == "__main__":
    main()
