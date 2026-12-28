"""Absorption of primary 11.2–13.6 eV photons in a uniform sphere.

Use the cold H₂ fit of Draine & Bertoldi (1996), eqs. 35–39
(https://arxiv.org/pdf/astro-ph/9603032#page=12), with the Draine field
and mean yield from Sternberg et al. (2014), §§2–3
(https://arxiv.org/pdf/1404.5042#page=5).
"""
import numpy as np
from scipy.special import exprel


DRAINE_RATE = 5.8e-11   # unshielded dissociations per molecule per second
DRAINE_FLUX = 2.07e7    # scalar photon flux in cm⁻² s⁻¹
YIELD = 0.12            # dissociations per primary molecular absorption
_N0 = 5.e14             # molecules cm⁻²
_A = 8.5e-4
_WING = .035*np.exp(-_A)
_K = _N0*DRAINE_RATE/(YIELD*DRAINE_FLUX*(.965 + _WING))
_z, _w = np.polynomial.legendre.leggauss(64)
_z, _w = (_z + 1)/2, _w/2


def _lines(x, b):
    """Band absorption density −dU/dx and line-only transmission U at x = N₂/N₀."""
    core = b/(b + x)
    s = np.sqrt(1 + x)
    wing = np.exp(-_A*(s - 1))
    rate = _K*(.965*core**2 + _WING*wing/s)
    absorbed = _K*(.965*x*core + 2*_WING*(1 - wing)/_A)
    return rate, 1 - absorbed


def subgroups():
    """Return photon fractions and H₂ absorption cross sections [cm²/molecule].

    Split each LW source in these fractions, hold continuum cross sections
    fixed and transport the groups independently. The sum of transmitted
    fractions approximates the line-only transmission at b = 2 km/s.
    Correlating opacities along a ray ignores relative Doppler shifts.
    """
    b = 2.
    core, wing = _K*.965*b, _K*2*_WING/_A
    # U(x) = 1-core-wing + core*b/(b+x) + wing*exp[a*(1-sqrt(1+x))].
    # Sample its inverse Laplace transform per d ln(t), t = N₀ σ.
    t = np.geomspace(1.e-8, 16., 32)
    w = core*b*t*np.exp(-b*t)
    w += wing*_A*np.exp(_A-t-_A**2/(4*t))/(2*np.sqrt(np.pi*t))
    # Match saturation and the unshielded rate exactly.
    w *= (core+wing)/w.sum()
    sigma = t*DRAINE_RATE/(YIELD*DRAINE_FLUX*(w @ t))
    return np.r_[1-core-wing, w], np.r_[0., sigma]


def shielding(NH2, b=2., *, step=None):
    """Dissociation rate relative to its thin value behind NH2 molecules/cm².

    Supply Doppler width b in km/s and apply dust attenuation separately.
    With step, average the rate over the next step molecules/cm² of cold
    H₂. The illuminating spectrum and continuum attenuation are held fixed.
    """
    NH2, b = np.broadcast_arrays(NH2, b)
    if (np.any(~np.isfinite(NH2) | (NH2 < 0.))
            or np.any(~np.isfinite(b) | (b <= 0.))):
        raise ValueError("Need finite NH2 >= 0 and b > 0")
    x = NH2/_N0
    if step is None:
        return _lines(x, b)[0]/(_K*(.965 + _WING))
    d = np.asarray(step)/_N0
    if np.any(~np.isfinite(d) | (d < 0.)):
        raise ValueError("Need a finite nonnegative H₂ column increment")
    # Integrate the two terms of the fit. d/span is the change in √(1+x)
    # without cancellation for a small increment after a large column.
    u = np.sqrt(1. + x)
    span = u + np.sqrt(1. + x + d)
    core = .965*(b/(b+x))*(b/(b+x+d))
    wing = 2*_WING*np.exp(-_A*(u-1.))*exprel(-_A*d/span)/span
    return (core + wing)/(.965 + _WING)


def competition(NH2, tau, b=2., *, internal=False):
    """Return fractions absorbed by H₂, absorbed by continuum and escaping.

    Supply the diameter column NH2 [molecules cm⁻²], gray continuum absorption
    depth tau across that diameter and Doppler width b [km/s]. Inputs broadcast.
    External beams illuminate the disk uniformly. With internal=True, count
    photons emitted isotropically throughout the volume at uniform emissivity.
    Both use a Draine spectrum, an approximation for unresolved atomic emission
    lines. Omit scattering and fluorescent transfer.

    Combining a fixed yield with the shielding fit leaves 1.68% transmission
    at infinite column for b=2 and tau=0. For b above 3.492 km/s the fit can
    exhaust the band at finite column. Reject negative diameter transmission.
    """
    N, t, b = (np.asarray(a, float)[..., None] for a in (NH2, tau, b))
    if (any(np.any(~np.isfinite(a) | (a < 0)) for a in (N, t, b))
            or np.any(b == 0)):
        raise ValueError("Need finite NH2 >= 0, tau >= 0 and b > 0")
    x = N/_N0
    if np.any(_lines(x, b)[1] < 0):
        raise ValueError("Negative LW transmission for this column and Doppler width")

    # Logarithmic sampling resolves thin surface layers. Stop at 48 continuum depths.
    end = 48/np.maximum(t, 48.)
    span = np.maximum(1., x*end/np.minimum(b, 1.))
    scale, length = end/span, np.log1p(span)
    u = scale*np.expm1(length*_z)
    w = _w*length*(scale + u)*np.exp(-t*u)

    # Fraction of paths reaching u diameters and density of paths ending there.
    if internal:
        reach, finish = (1 - u)**2*(1 + u/2), 1.5*(1 - u*u)
    else:
        reach, finish = 1 - u*u, 2*u
    rate, remaining = _lines(x*u, b)
    chord = w*reach
    molecular = np.sum(chord*x*rate, axis=-1)
    continuum = np.sum(chord*t*remaining, axis=-1)
    escape = np.sum(finish*w*remaining, axis=-1)
    total = molecular + continuum + escape
    if not np.all(np.abs(total - 1) < 1.e-7):
        raise ValueError("LW quadrature failed to resolve the absorption layer")
    return molecular/total, continuum/total, escape/total
