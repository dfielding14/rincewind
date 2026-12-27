"""Oxygen ground-state bound-free cross sections, O I through O VIII.

Verner et al. (1996), Eq. 1 and Table 1, switching to Verner & Yakovlev
(1995) subshell fits at the K edge as in phfit2.f (version 2).
https://www.pa.uky.edu/~verner/photo.html
"""

import numpy as np

# Energies in eV. K_EDGE lists the *additional* edges of O I through O VI.
THRESHOLD = np.array([13.62, 35.12, 54.94, 77.41, 113.9, 138.1, 739.3, 871.4])
K_EDGE = np.array([538., 558.1, 584., 614.4, 649.1, 683.7])
EDGES = np.sort(np.r_[THRESHOLD, K_EDGE])

# E0 (eV), sigma0 (Mb), ya, P, yw, y0, y1. Trailing zeros omitted.
_OUTER = [
    (1.240, 1745., 3.784, 17.64, .07589, 8.698, .1271),
    (1.386, 59.67, 31.75, 8.943, .01934, 21.31, .01503),
    (.1723, 675.3, 385.2, 6.822, .1191, .003839, .4569),
    (.2044, .8659, 493.1, 8.785, 3.143, 332.8, 42.85),
    (2.854, 16420., 1.792, 26.47, 28.36, .03036, .05554),
    (7.824, 68.64, 32.10, 5.495),
    (87.09, 132.9, 25.35, 2.336),
    (27.54, 855.4, 32.88, 2.963),
]
_S1 = [(177.4, 32.37, 381.2, 1.083), (169., 35.84, 189.4, 1.185),
       (162., 39.39, 110.4, 1.289), (159.3, 41.23, 114.1, 1.287),
       (137.7, 57.35, 54.86, 1.540), (135.4, 60.29, 56.82, 1.533)]
_S2 = [(19.94, 241.5, 3.241, 8.037), (17.59, 196.2, 4.020, 7.999),
       (15.94, 121.7, 6.156, 7.271), (7.942, 106.3, 9.708, 8.183),
       (8.467, 96.41, 22.87, 6.061), (9.141, 68.96, 38.96, 4.943)]
_P2 = [(13.91, 122000., 1.364, 11.40, .4103), (17.45, 518.6, 17.28, 4.995, .02182),
       (20.67, 231.8, 71.36, 3.618, .05538), (19.37, 161.9, 73.12, 3.648, .03760)]


def _fit(E, E0, sigma0, ya, p, yw=0., y0=0., y1=0., ell=0):
    x = E/E0 - y0
    y = np.sqrt(x*x + y1*y1)
    return 1.e-18*sigma0*((x-1)**2 + yw*yw)*y**(.5*p-5.5-ell)*(1+np.sqrt(y/ya))**(-p)


def cross_sections(energy, inner=False):
    """Cross sections in cm², shape (8, groups), for photon energies in eV.

    By default count channels assigned to adjacent ion stages. K ionization
    of Li-like O VI leaves bound He-like 1s2s and is included. inner=True
    returns only the separate O I–V K channels, which can eject Auger
    electrons. Add the two arrays for total fitted absorption. Resonances
    are smoothed and there are no final-state branching probabilities.
    """
    E = np.atleast_1d(np.asarray(energy, float))
    if E.ndim != 1 or not E.size or not np.all((E > 0) & (E <= 5.e4)):
        raise ValueError("Need photon energies in (0, 50000] eV in a scalar or vector")
    s = np.zeros((8, E.size))
    if inner:
        for q, edge in enumerate(K_EDGE[:5]):
            high = E >= edge
            s[q, high] = _fit(E[high], *_S1[q])
        return s
    for q, eth in enumerate(THRESHOLD):
        low = E >= eth
        if q < 6:
            high = E >= K_EDGE[q]
            low &= ~high
            s[q, high] = _fit(E[high], *_S2[q])
            if q < 4:
                s[q, high] += _fit(E[high], *_P2[q], ell=1)
            if q == 5:
                s[q, high] += _fit(E[high], *_S1[q])
        s[q, low] = _fit(E[low], *_OUTER[q])
    return s
