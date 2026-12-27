"""Predict Hβ luminosity in a spherical wind with illuminated clouds."""

import numpy as np

from rincewind import radiation as rad
from rincewind.bubble import bubble
from rincewind.clouds import Clouds
from rincewind.emission import emission
from rincewind.observables import Units


def balmer(run, units, photon_rate):
    """Illuminate the final frame and project its optically thin Hβ emission."""
    gas = units.to_radiation(X=1/1.4, mu=.61)
    if not np.isclose(run["cloud_temperature"]*gas.temperature, 1.e4):
        raise ValueError("Use cloud gas at 10,000 K with these line coefficients")
    alpha_B = 2.59e-13     # cm³/s, case B
    gamma_beta = 1.24e-25  # erg cm³/s
    bins = rad.groups(4)
    stars = rad.blackbody(bins, 4.e4, photon_rate)
    light = rad.hydrogen_transport(run, gas, bins, stars, cooling=None,
                                   distributed=True, cold_recombination=alpha_B)

    # x varies between the cloud surface and core. Use the volume mean of x².
    emissivity = gamma_beta * light["cold_nH"]**2 * light["cold_ionized_squared"]
    sky = emission(run, [0., .25, .5, .75], np.arange(-500., 501., 10.), units=units,
                   cold_emissivity=emissivity, mix_fraction=0., sigma_kms=20.)

    # Compare the luminosity to an independent count of the ionizations.
    ionizations = light["cold_absorbed"].sum() + light["cold_collisional"].sum()
    expected = ionizations * gamma_beta/alpha_B
    missed = sky["outside_aperture"].sum() + sky["outside_velocity"].sum()
    np.testing.assert_allclose(sky["luminosity"].sum() + missed, expected, rtol=1.e-7)
    return sky, expected


def main():
    temperature = .5 * 10**-1.5
    clouds = Clouds(mdot=.2, velocity=.3, mass=1.e-5, temperature=temperature)
    run = bubble(.1, 50., 5., n=64, end=1., frames=20, clouds=clouds)
    speed = np.sqrt(rad.K_B * 1.e4 / (.61 * rad.M_H * temperature)) / 1.e5
    units = Units(length_kpc=.5, velocity_kms=speed, mass_msun=1.e7)
    for rate in (1.e53, 1.e54):
        sky, total = balmer(run, units, rate)
        print(f"{rate:.0e} photons/s gives {total:.3g} erg/s in Hβ")
        print(f"  Fraction in the observed window {sky['luminosity'].sum()/total:.1%}")


if __name__ == "__main__":
    main()
