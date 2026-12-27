"""How fast can an optically thin gas cool through the 158 μm [C II] line?"""

import numpy as np
from scipy.integrate import quad

from rincewind.radhydro import cii
from rincewind.radiation.atoms import K_B

CARBON = 2.e-4                 # C+ per H nucleus
PARTICLES = 1.1 + 2.*CARBON    # neutral H, He, C+ and electrons


def cooling_time(Pk, dilute=False):
    """Time [s] from 240 to 80 K at fixed composition and P/kB [K cm^-3]."""
    def seconds_per_kelvin(T):
        nH = Pk/(PARTICLES*T)
        down = cii.collisions(T, CARBON*nH, nH)
        if dilute:
            up = 2.*np.exp(-cii.ENERGY/(K_B*T))*down
            power = cii.ENERGY*up
        else:
            power = cii.emission(T, down).power
        return 2.5*K_B*PARTICLES/(CARBON*power)

    return quad(seconds_per_kelvin, 80., 240., points=[100.])[0]


if __name__ == "__main__":
    yr = 3.15576e7
    print("P/kB [K cm^-3]   Dilute [yr]   Two levels [yr]   Extra time [yr]")
    for Pk in [1.e4, 1.e5, 1.e6, 1.e7]:
        dilute = cooling_time(Pk, dilute=True)/yr
        total = cooling_time(Pk)/yr
        print(f"{Pk:14.0e} {dilute:13.1f} {total:17.1f} {total-dilute:17.1f}")
