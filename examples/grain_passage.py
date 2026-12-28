"""How much radius does a grain lose while gas cools at fixed pressure?"""

import numpy as np

from rincewind.radhydro import grain_passage, solar_cooling
from rincewind.radiation.atoms import K_B, M_H


def descent(peak, pressure=1.e5):
    """Cool to 10⁵ K at P/kB [K cm⁻³]. Return duration [Myr] and loss [nm]."""
    T, cooling = solar_cooling()
    # Take H and He as fully ionized for the equation of state.
    particles = 2. + 3./12.             # electrons and ions per H nucleus
    mass = (1. + 4./12.)*M_H            # g per H nucleus
    nH = pressure/(particles*T)
    cp = 2.5*particles*K_B/mass
    power = cooling*nH/mass
    t, _, da = grain_passage.exposure(
        None, T, nH, cp*T, power, cp*np.asarray(peak), cp*1.e5)
    return np.asarray(t)/3.15576e13, np.asarray(da)*1.e7


if __name__ == "__main__":
    peaks = [3.e5, 5.e5, 1.e6, 2.e6, 4.e6]
    t, da = descent(peaks)
    print("Peak [K]    Time [Myr]    Graphite [nm]   Silicate [nm]")
    for T, dt, (c, s) in zip(peaks, t, da):
        print(f"{T:8.1e} {dt:12.3f} {c:16.3f} {s:15.3f}")
