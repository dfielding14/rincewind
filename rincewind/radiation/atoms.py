"""Ground-state hydrogen and helium in a dilute plasma with Maxwellian electrons.

Transitions are ordered by the lower charge state, H I, He I, He II.
The five populations are ordered H I, H II, He I, He II, He III.
"""

import numpy as np

EV = 1.602176634e-12  # erg
K_B = 1.380649e-16  # erg/K
M_H = 1.6726219e-24  # g per hydrogen nucleus
THRESHOLD = np.array([13.60, 24.59, 54.42])  # eV


def _positive(values, name):
    values = np.atleast_1d(np.asarray(values, float))
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"Need positive, finite {name} in a scalar or vector")
    return values


def cross_sections(energy):
    """Bound-free cross sections in cm², shape (3, groups), for energies in eV.

    Verner et al. (1996), Eq. 1 and Table 1. Resonances are smoothed.
    https://www.pa.uky.edu/~verner/photo.html
    """
    E = _positive(energy, "photon energies")
    if np.any(E > 5.e4):
        raise ValueError("The photoionization fits extend to 50 keV")
    # One row per absorber. E0 is in eV and sigma0 in megabarns.
    E0, sigma0, ya, p, yw, y0, y1 = np.array([
        [.4298, 54750., 32.88, 2.963, 0., 0., 0.],
        [13.61, 949.2, 1.469, 3.188, 2.039, .4434, 2.136],
        [1.720, 13690., 32.88, 2.963, 0., 0., 0.],
    ]).T
    # Evaluate only in the fitted range, then mask subthreshold groups.
    x = np.maximum(E[:, None], THRESHOLD)/E0 - y0
    y = np.sqrt(x*x + y1*y1)
    shape = ((x-1)**2 + yw*yw) * y**(.5*p-5.5) * (1+np.sqrt(y/ya))**(-p)
    return np.where(E[:, None] >= THRESHOLD, 1.e-18*sigma0*shape, 0.).T


def rates(temperature):
    """Impact ionization and total recombination in cm³/s, each (cells, 3).

    Supply temperatures in K. Multiply both coefficients by the electron
    number density to obtain rates per ion. The recombination coefficients
    include capture to the ground state (case A). Outside the temperature
    ranges below we extrapolate the same nonrelativistic fits.
    """
    T = _positive(temperature, "temperatures")[:, None]

    # Voronov (1997), kT from (1, 1, 3) eV to 20 keV. Use his rounded dE.
    # https://www.pa.uky.edu/~verner/col.html
    dE, p, a, x, k = np.array([
        [13.6, 0., 2.91e-8, .232, .39],
        [24.6, 0., 1.75e-8, .180, .35],
        [54.4, 1., 2.05e-9, .265, .25],
    ]).T
    u = dE/(T*(K_B/EV))
    impact = a*(1+p*np.sqrt(u))/(x+u) * u**k * np.exp(-u)

    # Verner & Ferland (1996), Eq. 4 and Table 1, 3 to 10^9 K.
    # Use their broad-range He I fit (b). https://www.pa.uky.edu/~verner/rec.html
    a, b, T0, T1 = np.array([
        [7.982e-11, .7480, 3.148, 7.036e5],
        [9.356e-10, .7892, .04266, 4.677e6],
        [1.891e-10, .7524, 9.370, 2.774e6],
    ]).T
    s = np.sqrt(T/T0)
    recombination = a/(s*(1+s)**(1-b)*(1+np.sqrt(T/T1))**(1+b))

    # Only He+ has a bound electron to excite during dielectronic capture.
    # Badnell (2006), Kelvin table Z=2, N=M=1, 10 to 10^7 K.
    # https://amdpp.phys.strath.ac.uk/tamoc/DATA/DR/
    E = np.array([4.633e5, 5.532e5, 8.887e5])
    c = np.array([1.417e-3, 2.235e-4, -2.185e-5])
    recombination[:, 1] += (np.exp(-E/T) @ c) / T[:, 0]**1.5
    return impact, recombination


def _populations(ratios):
    """Normalize the adjacent-stage ratios separately for H and He."""
    h, he, he_plus = ratios.T
    h0 = 1/(1+h)
    he0 = 1/(1+he+he*he_plus)
    return np.column_stack((h0, h0*h, he0, he0*he, he0*he*he_plus))


def equilibrium(temperature, *, nH=None, photo=None, helium=.1):
    """Ionization equilibrium fractions (cells, 5) at fixed temperature (K).

    With no radiation, electron density cancels and the ratio of adjacent
    populations is impact/recombination. For a prescribed field, provide
    nH in nuclei/cm³, photo in s⁻¹ per ion (cells, 3) and helium = nHe/nH.
    Solve for the electron density from charge neutrality. The radiation
    field stays fixed even if these fractions would change the opacity.
    """
    impact, recombination = rates(temperature)
    if photo is None:
        return _populations(impact/recombination)
    nH = np.broadcast_to(_positive(nH, "hydrogen densities"), (len(impact),))
    photo = np.broadcast_to(np.asarray(photo, float), impact.shape)
    if (np.ndim(helium) or not 0 <= helium < np.inf
            or not np.all(np.isfinite(photo) & (photo >= 0))):
        raise ValueError("Need nonnegative finite helium abundance and photoionization rates")
    photo_per_h = photo/nH[:, None]

    def infer(charge):
        # charge = ne/nH. The extra coefficient is the photo rate / ne.
        f = _populations((impact + photo_per_h/charge[:, None])/recombination)
        return f, f[:, 1] + helium*(f[:, 3] + 2*f[:, 4])

    # As ne rises, each adjacent-stage ratio and the inferred charge can
    # only fall. The charge inferred at full ionization thus bounds the
    # solution from below. Cells with zero inferred charge stay neutral.
    hi = np.full(len(impact), 1.+2*helium)
    _, lo = infer(hi)
    lo = np.where(lo > 0., lo, hi)
    for _ in range(52):
        # Bisect in log space to resolve even very weakly ionized gas.
        mid = np.sqrt(lo)*np.sqrt(hi)
        f, charge = infer(mid)
        lo = np.where(charge > mid, mid, lo)
        hi = np.where(charge <= mid, mid, hi)
    return f
