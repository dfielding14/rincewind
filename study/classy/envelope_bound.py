"""Can pressure-balanced warm gas coexist with the measured Hα emitters?"""
import numpy as np

from .balmer_bound import Balmer, L_UNIT, contrast, maximum_slit, response_limit
from .envelope import HOST, PC, cooling, load_hosts

GAMMA = 3.56e-25  # erg cm^3 / s, per electron and proton pair


def loss_ratio(temperature, psi, zmin, nmin=0.01, radius_kpc=2.7):
    """Lower limit on warm power per Hα luminosity, and low-density allowance.

    Grant both phases the 10^4 K recombination coefficient. Use the minimum
    Wiersma net cooling coefficient between zmin and twice solar. Below nmin
    bound the equivalent Hα luminosity by the available volume.
    """
    t, n, rates, _, _ = cooling()
    if not (
        0 < psi < 1
        and 0 <= zmin <= 2
        and temperature >= 1.0e4
        and radius_kpc > 0
        and np.log10(temperature) <= t[-1]
        and 10 ** n[0] <= nmin <= 10 ** n[-1]
    ):
        raise ValueError("Invalid filling, temperature, abundance, density or radius")
    i = max(0, np.searchsorted(n, np.log10(nmin), side="right") - 1)
    hhe, metal = rates[:, i:, 0], rates[:, i:, 1]
    # At density knots take the smaller of the two endpoint abundances.
    # Interpolating their minima gives a lower bound at any temperature.
    low = np.minimum(hhe + zmin * metal, hhe + 2.0 * metal).min(axis=1)
    warm = max(0.0, np.interp(np.log10(temperature), t, low))
    equivalent = GAMMA * (2.3 / 2) ** 2 * (1.0 + psi / (1.0 - psi) * (temperature / 1.0e4) ** 2)
    volume = 4 * np.pi / 3 * (1000 * PC * radius_kpc) ** 3
    return warm / equivalent, equivalent * nmin**2 * volume


def luminosity_floor():
    """Nominal and relaxed wind luminosity floors in erg/s. See BALMER.md."""
    h = Balmer([0.27, 2.7])
    w = contrast(72.0, 150.0)
    f = w @ h.flux
    err = np.sqrt(w @ h.cov @ w)
    scale = L_UNIT / response_limit(w, h.base)
    nominal = scale * f / maximum_slit()
    relaxed = scale * (f - 2 * err) * 0.9**2 / (1.2 * maximum_slit(0.83))
    return np.array([nominal, relaxed])


def main():
    host = load_hosts()[HOST]
    power = 4.3e41 * host["sfr"]
    ha = luminosity_floor()
    print("Minimum net warm cooling / launch power at 100,000 K")
    print("Cold filling    Z / solar      nominal     relaxed")
    for psi in (0.02, 0.1):
        for z in (host["Zcool"], 10 ** (8.15 - 8.69)):
            ratio, allowance = loss_ratio(1.0e5, psi, z)
            a, b = ratio * np.maximum(ha - allowance, 0.0) / power
            print(f"{psi:8.2f}      {z:8.3f}    {a:10.2f}   {b:9.2f}")


if __name__ == "__main__":
    main()
