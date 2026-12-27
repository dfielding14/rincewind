"""Switch on stars and a wind in a spherical hydrogen cooling flow."""

import numpy as np

from rincewind import radhydro
from rincewind.radiation import spectra

pc = 3.085677581e18
Myr = 3.15576e13
solar_rate = 1.98847e33 / (1.e-6*Myr)  # g/s per solar mass per year


def main():
    radius, vc = 200*pc, 130.e5
    edges = radius*np.r_[np.geomspace(.05, 1., 25)[:-1], np.geomspace(1., 100., 38)]
    bands = spectra.groups(2)
    net = radhydro.hydrogen(bands)
    flow, mdot = radhydro.cooling_flow(edges[0], edges[-1], vc, .1*radius, net)
    stars = spectra.blackbody(bands, 40000., 1.e54)

    def phi(r):
        return vc**2*(np.log(r/edges[-1])-1.)

    cases = {
        "CIE": dict(mode="cie"),
        "Dark NEI": dict(self_light=False),
        "Stars and gas light": dict(photons=stars),
        "Add wind": dict(photons=stars, mass=7*solar_rate, power=4.e42),
    }
    print(f"Initial supply = {mdot/solar_rate:.3f} solar masses/year")
    print("At 0.5 Myr             Halo accreted / supply     H I at b = 200 pc [cm^-2]")
    for name, options in cases.items():
        wind = radhydro.Wind(edges, radius, net, potential=phi, reservoir=flow,
                             annuli=12, **options)
        state = wind.advance(wind.initial_flow(flow), .5*Myr)
        sink, outer = state.boundary
        # Subtract accreted ejecta. The outer mass export is negative for inflow.
        fraction = (sink[0]-sink[3])/(-outer[0])
        neutral = radhydro.columns(wind, state, [radius])[0, 0]
        print(f"{name:20}   {fraction:13.4f}                  {neutral:.3g}")


if __name__ == "__main__":
    main()
