"""An ionizing star cluster in a spherical hydrogen cloud. All units are cgs."""

import numpy as np

from rincewind import radhydro
from rincewind.radiation import spectra

pc = 3.085677581e18
Myr = 3.15576e13


def cluster(**options):
    bands = spectra.groups(2)
    edges = np.linspace(0., 250.*pc, 51)
    return radhydro.Wind(
        edges,
        radius=edges[10],   # 50 pc
        plasma=radhydro.hydrogen(bands),
        mass=9.5e23,         # g/s
        power=1.e39,         # erg/s
        photons=spectra.blackbody(bands, 40000., 1.e49),
        injected=[0., 1.],   # the added hydrogen is ionized
        **options,
    )


def main():
    wind = cluster()
    state = wind.initial(nH=1., temperature=8000.)
    print("Age [Myr]    Peak speed [km/s]    Peak T [K]    H I at b=50 pc [cm^-2]")
    for age in (.01, .05, .1, .2, .5):
        state = wind.advance(state, age*Myr)
        gas = wind.profile(state)
        neutral = radhydro.columns(wind, state, [50.*pc])[0, 0]
        speed = gas["velocity"].max()/1.e5
        print(f"{age:5.2f}       {speed:9.1f}           {gas['temperature'].max():.3g}"
              f"         {neutral:.3g}")
    budget = wind.residuals(state)
    injected = float(state.source[2] + state.source[4])
    print(f"Energy residual / injected energy = {budget['energy']/injected:.3g}")


if __name__ == "__main__":
    main()
