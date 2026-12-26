"""Hydrogen photoionization equilibrium in a frozen spherical wind.

Approximate the angle-integrated spectrum at each shell by one parallel
beam when computing the interior of a cloud. Use the chord-averaged
cross section at all angles in the spherical wind transfer.
"""

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from .atoms import EV, THRESHOLD, cross_sections, rates
from .clouds import _field, _snapshot
from .spectra import free_free
from .transfer import transport


def _fractions(u, c):
    """H II and H I for Gamma/(alpha n) = u, impact/alpha = c."""
    # Balance is (1+c)*x² + (u-c)*x - u = 0 for the H II fraction x.
    # Evaluate both fractions directly, retaining even trace H I or H II.
    den = np.hypot(u+c, 2*np.sqrt(u)) + u+c
    h = np.divide(2*u, den, out=np.zeros_like(u), where=den > 0)
    return (c+h)/(1+c), 1/(1+c+u+h)


@lru_cache(maxsize=8)
def _quadrature(order):
    """Gaussian nodes and weights on [0,1], plus weights up to each node.

    Integrate the interpolating Legendre polynomial using
    (2k+1) P_k = d(P_{k+1} - P_{k-1})/dx for k >= 1.
    """
    x, w = leggauss(order)
    p = legvander(x, order)
    primitive = np.column_stack((1+x, p[:, 2:] - p[:, :-2]))
    partial = (.25*w)*(primitive @ p[:, :-1].T)
    return .5*(1+x), .5*w, partial


def _beam(diameter, ratio, u0, impact, order):
    """Integrate in z = sigma_max * neutral column for active clouds.

    diameter = 2 R n sigma_max, ratio = sigma_g / sigma_max,
    u0 = F_g sigma_g / (alpha n), impact = C/alpha.
    """
    nodes, weights, partial = _quadrature(order)
    # Find the neutral column through the center. dl/dz = 1/(D*y)
    # for distance l in units of the diameter, neutral fraction y.
    # This derivative decreases with z, so start Newton at a lower bound.
    zmax = diameter*_fractions(u0.sum(-1), impact)[1]
    for _ in range(40):
        # log(1+z) resolves the illuminated surface even in an opaque core.
        scale = np.log1p(zmax)[:, None]
        z = np.expm1(scale*nodes)
        jac = scale*(1+z)
        transmission = np.exp(-z[..., None]*ratio)
        u = np.einsum("ijg,ig->ij", transmission, u0)
        ion, neutral = _fractions(u, impact)
        distance = jac/(diameter[:, None]*neutral)
        error = 1 - distance @ weights
        if np.max(np.abs(error), initial=0.) < 5.e-13:
            break
        end = np.sum(u0*np.exp(-zmax[:, None]*ratio), axis=-1)
        zmax += diameter * _fractions(end, impact)[1] * error
    else:
        raise RuntimeError("Failed to find diameter column. Increase order.")

    # Fraction 1-l^2 of chords reaches distance l inside the cloud.
    length = distance @ partial.T
    area = (1-length**2)*weights
    absorbed = ratio*np.einsum("ij,ijg->ig", area*jac, transmission)
    # Check column quadrature by averaging the fraction absorbed at
    # chord ends over the geometric area distribution 2l dl.
    ends = -np.expm1(-z[..., None]*ratio)
    direct = np.einsum("ij,ijg->ig", 2*weights*length*distance, ends)
    volume = 1.5 * area*distance
    norm = volume.sum(-1)
    if (np.any(area < 0) or np.max(np.abs(norm-1), initial=0.) > 1.e-8
            or np.any(absorbed > 1.+1.e-8) or not np.allclose(direct, absorbed, atol=0., rtol=1.e-8)):
        raise RuntimeError("Unresolved ionization profile. Increase order.")
    return (absorbed, np.sum(volume*ion, -1)/norm, np.sum(volume*ion**2, -1)/norm,
            np.sum(volume*ion*neutral, -1)/norm)


def hydrogen_skin(radius, density, flux, sigma, recombination, impact=0., *, order=64):
    """Equilibrium of H inside homogeneous spheres illuminated by a beam.

    Supply radii [cloud class, shell] in cm, H density [shell] in cm^-3,
    incident photon flux [shell, group] in cm^-2 s^-1, cross sections
    [group] in cm^2 and H rate coefficients (scalars, cm^3 s^-1).

    Return absorption probability for a geometric hit [class, shell, group]
    and volume means of x, x^2 and x*(1-x) [class, shell], where x is the
    H II fraction. Missing clouds (radius zero) have zero entries.
    """
    radius, density, flux, sigma = (np.asarray(p, float) for p in (radius, density, flux, sigma))
    if (radius.ndim != 2 or not radius.size or density.shape != (radius.shape[1],)
            or sigma.ndim != 1 or not sigma.size or flux.shape != (density.size, sigma.size)
            or np.any(density <= 0.) or not 0 < recombination < np.inf
            or not 0 <= impact < np.inf or not isinstance(order, (int, np.integer)) or order < 4
            or any(not np.all(np.isfinite(a) & (a >= 0.)) for a in (radius, density, flux, sigma))):
        raise ValueError("Invalid hydrogen cloud inputs or quadrature order")
    result = (np.zeros((*radius.shape, len(sigma))), *(np.zeros_like(radius) for _ in range(3)))
    s = sigma.max()
    if s == 0.:
        x, y = _fractions(np.zeros_like(radius), impact/recombination)
        for array, value in zip(result[1:], (x, x**2, x*y)):
            array[:] = np.where(radius > 0., value, 0.)
        return result
    k, j = np.nonzero(radius)
    # Bound temporary [cloud, column node, energy] arrays.
    block = max(1, 4_000_000//((2*len(sigma)+12)*order))
    for start in range(0, k.size, block):
        a, b = k[start:start+block], j[start:start+block]
        u = flux[b]*sigma/(density[b, None]*recombination)
        beam = _beam(2*radius[a, b]*density[b]*s, sigma/s, u, impact/recombination, order)
        for array, active in zip(result, beam):
            array[a, b] = active
    return result


def hydrogen_transport(data, units, bins, stars, *, frame=-1, cooling=free_free, mixing=None,
                       distributed=False, rays=2, order=64, rtol=1.e-7, maxiter=100,
                       cold_recombination=None, dark_start=False):
    """Couple wind transfer to stationary hydrogen ionization in both phases.

    Use the same spherical profiles, sources and units as cloud_transport.
    Keep temperatures, mass densities and H mass fraction fixed. Omit He
    opacity and electrons. Use case A and electron impact. Override the
    cold recombination coefficient in cm^3/s with cold_recombination.

    Inside a cloud the scalar photon flux acts as a single parallel beam.
    Shell emission, including mixing light, has no parent absorption.
    Increase order to resolve the interior and rays to refine wind angles.
    See docs/radiation-clouds.md for assumptions and returned rates.
    """
    if not 0 < rtol < 1 or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError("Need 0 < rtol < 1 and positive maxiter")
    w = _snapshot(data, units, bins, stars, frame, cooling, mixing, distributed)
    sigma = cross_sections(w.energy)[0]
    impact_h, alpha_h = (v[:, 0] for v in rates(w.hot_temperature))
    impact_c, alpha_c = (v[0, 0] for v in rates(w.cold_temperature))
    if cold_recombination is not None:
        alpha_c = cold_recombination

    def state(flux):
        # x and y denote H II and H I. Cloud quantities are volume means.
        xh, yh = _fractions((flux @ sigma)/(w.hot_nH*alpha_h), impact_h/alpha_h)
        prob, xc, xc2, xy = hydrogen_skin(w.radius, w.cold_nH, flux, sigma, alpha_c,
                                          impact_c, order=order)
        hot = (w.hot_nH*yh)[:, None]*sigma
        cold = w.area[..., None]*prob
        opacity = hot + (cold*w.filling[..., None]).sum(0)
        return opacity, hot, cold, xh, yh, xc, xc2, xy

    # Iterate on the combined field. Linearity lets us separate the sources
    # once their common opacity is known. Try both transparent and CIE starts.
    shells = w.shells if w.layers is None else w.shells + w.layers
    point = w.stars
    if w.stars.ndim == 2:
        point = np.zeros_like(w.energy)
        shells = shells + w.stars
    opacity = np.zeros_like(shells)
    if dark_start:
        opacity = state(opacity)[0]
    for iteration in range(1, maxiter+1):
        field = transport(w.edges, opacity, point, shells, rays=rays)
        flux = field.path.sum(0)/w.volume[:, None]
        previous = opacity
        opacity, hot, cold, xh, yh, xc, xc2, xy = state(flux)
        change = np.max(np.abs(previous-opacity)/np.maximum(opacity, 1.e-300))
        if change < rtol:
            break
    else:
        raise RuntimeError(f"Hydrogen equilibrium failed after {maxiter} iterations (change {change:.3g})")

    result, path = _field(w, opacity, rays)
    # Multiply by filling last to retain even a trace population's rates.
    hot_loss = path*hot
    cold_loss = path[:, None]*cold*w.filling[..., None]
    excess = np.maximum(w.energy-THRESHOLD[0], 0.)*EV
    hot_weight = w.hot_nH**2*w.volume
    cold_weight = w.cold_nH**2*w.volume*w.filling
    result.update(hot_absorbed=hot_loss, cold_absorbed=cold_loss,
                  hot_heat=hot_loss @ excess, cold_heat=cold_loss @ excess,
                  hot_ionized=xh, cold_ionized=xc, cold_ionized_squared=xc2,
                  hot_collisional=hot_weight*impact_h*xh*yh, hot_recombined=hot_weight*alpha_h*xh**2,
                  cold_collisional=cold_weight*impact_c*xy, cold_recombined=cold_weight*alpha_c*xc2,
                  iterations=iteration, opacity_change=change)
    residual = 0.
    for phase in ("hot", "cold"):
        ionized = result[phase+"_absorbed"].sum((0, -1)) + result[phase+"_collisional"]
        recombined = result[phase+"_recombined"]
        error = np.abs(ionized-recombined)/np.maximum(recombined, 1.e-300)
        if not (error <= rtol).all():
            raise RuntimeError("Hydrogen transport failed local ion balance. Tighten convergence.")
        residual = max(residual, error.max())
    result["ion_balance"] = residual
    return result
