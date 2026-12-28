"""Passive mixing in a statistically stationary, continually stirred stellar source."""

import numpy as np


def _force_rate(omega, beta):
    """Set the pressure memory time from the squared velocity correlation."""
    # Measure rates in inverse residence times. The left side increases with h.
    # The root h = nu - 2 beta lies in [0, omega].
    lo = np.zeros_like(omega)
    hi = omega
    for _ in range(48):
        h = (lo + hi) / 2
        lhs = h * (1 + 3 * beta + h) * (1 + h / (1 + 4 * beta + h))
        below = lhs < 2 * omega**2
        lo = np.where(below, h, lo)
        hi = np.where(below, hi, h)
    return 2 * beta + (lo + hi) / 2


def stationary_diffusivity(k, *, longitudinal, wavelength, sound_speed, residence_time):
    """Estimate a passive scalar's response to a sustained gradient [cm²/s].

    Supply specific turbulent energy k [erg/g], mean stirring wavelength [cm],
    thermal adiabatic sound speed [cm/s] and gas mass / mass input rate [s].
    The longitudinal fraction is the share of kinetic energy in components
    of sqrt(density) times fluctuating velocity parallel to their nonzero
    Fourier wavevectors. It differs from the radial energy fraction. Inputs
    broadcast and can use consistent units other than cgs.

    Assumes isotropy, gamma = 5/3, fresh gas at rest and uncorrelated stirring.
    Includes loss of marked gas by renewal. Use inside a steady stellar source.
    See docs/cascade-delay.md for the assumptions and tests.
    """
    values = (k, longitudinal, wavelength, sound_speed, residence_time)
    k, f, wave, cs, t = np.broadcast_arrays(*(np.asarray(v, float) for v in values))
    if not all(np.isfinite(x).all() for x in (k, f, wave, cs, t)):
        raise ValueError("All inputs must be finite")
    if np.any((k < 0) | (cs < 0) | (wave <= 0) | (t <= 0)):
        raise ValueError("Require nonnegative energy and speed, positive wavelength and time")
    if np.any((f < 0) | (f > 1)):
        raise ValueError("The longitudinal energy fraction must lie in [0, 1]")

    gamma = 5 / 3
    beta = (gamma + 1) / 2
    variance = 2 * k / 3
    qt = 2 * np.pi * t / wave  # angular wavenumber times residence time

    # Pressure deflects transverse eddies and reverses sound waves.
    turn = qt * np.sqrt((1 - f) * k / 3)
    nu = _force_rate(turn, beta)
    transverse = 1 / (1 + beta + turn**2 / (1 + nu))

    acoustic2 = qt**2 * (cs**2 + gamma * variance)
    imbalance = 1 / (1 + acoustic2 / (gamma * (beta + gamma)))
    acoustic = (1 + gamma * imbalance) / ((1 + beta) * (1 + gamma) + acoustic2)
    return variance * t * ((1 - f) * transverse + f * acoustic)
