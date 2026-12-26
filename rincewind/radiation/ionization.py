"""Coupled H/He reactions and quasi-static radiative transfer. Units are cgs and eV."""

import numpy as np

from .atoms import EV, THRESHOLD, cross_sections, rates
from .transfer import transport


# The three transitions are H I <-> H II, He I <-> He II, He II <-> He III.
LOWER = [0, 2, 3]
UPPER = [1, 3, 4]


def volumes(edges):
    """Spherical cell volumes, stable when a shell is thin."""
    a, b = edges[..., :-1], edges[..., 1:]
    return (4*np.pi/3) * (b-a) * (b*b + b*a + a*a)


def electron_density(fractions, nH, helium=0.1):
    """Charge neutrality with helium = n(He)/n(H)."""
    x = np.asarray(fractions)
    return nH * (x[..., 1] + helium * (x[..., 3] + 2*x[..., 4]))


def absorber_density(nH, fractions, helium=0.1):
    """Number densities (cm⁻³) of H I, He I and He II."""
    abundance = np.asarray(nH)[..., None] * [1., helium, helium]
    return abundance * check_fractions(fractions)[..., LOWER]


def opacity(nH, fractions, energy, helium=0.1):
    """Bound-free absorption coefficient (cm⁻¹) at each photon energy (eV)."""
    return absorber_density(nH, fractions, helium) @ cross_sections(energy)


def check_fractions(x):
    x = np.asarray(x, float)
    if (x.shape[-1:] != (5,) or not np.all(np.isfinite(x) & (x >= 0))
            or not np.allclose(x[..., :2].sum(-1), 1., rtol=0., atol=1.e-12)
            or not np.allclose(x[..., 2:].sum(-1), 1., rtol=0., atol=1.e-12)):
        raise ValueError("Need nonnegative H I, H II, He I, He II, He III fractions summing to one per element")
    return x


def _backward(old, ion, rec):
    """Backward Euler with dimensionless rates (rate per ion times dt).

    Invert the two small tridiagonal matrices analytically. Each numerator
    is a sum of positive terms, including for trace neutral populations.
    """
    h, a, c = ion.T
    r, b, d = rec.T
    h0, h1, he0, he1, he2 = old.T
    x = np.empty_like(old)
    x[:, 0] = (h0+r)/(1+h+r)
    x[:, 1] = (h1+h)/(1+h+r)
    norm = 1 + a + b + c + d + a*c + a*d + b*d
    x[:, 2] = ((1+c+d)*he0 + b*(he0+he1) + b*d)/norm
    x[:, 3] = (he1 + a*(he0+he1) + d*(he1+he2) + a*d)/norm
    x[:, 4] = ((1+a+b)*he2 + c*(he1+he2) + a*c)/norm
    return x


def step(edges, nH, temperature, fractions, dt, energy, stars, shells, *,
         helium=0.1, rays=2, rtol=1.e-8):
    """Advance H/He and the absorbing field for dt seconds at fixed gas conditions.

    Supply shell faces (cm), nH (nuclei/cm³), temperature (K), fractions
    [N,5], group energies (eV), star and shell photon rates [G] and [N,G].
    Stars may instead be distributed among the shells as rates [N,G].
    See transport() for angular quadrature. The backward Euler step uses
    the same populations for absorption, charge neutrality and reactions.
    Halving a failed step enforces nonlinear convergence only. Shorten dt
    independently to check temporal accuracy.

    Returns the final fractions and electron density, mean scalar photon
    flux and photoionization rates, and integrated photon, reaction and
    energy budgets. The first axis of radiation arrays separates stars
    from shell light. See docs/radiation.md for shapes.
    """
    edges, nH, energy, stars, shells = (np.asarray(a, float) for a in
                                         (edges, nH, energy, stars, shells))
    x = check_fractions(fractions)
    sigma = cross_sections(energy)
    impact, recombine = rates(temperature)
    n = nH.size
    if (edges.shape != (n+1,) or nH.shape != (n,) or x.shape != (n, 5)
            or len(impact) != n or energy.ndim != 1 or stars.shape not in (energy.shape, shells.shape)
            or shells.shape != (n, energy.size) or not np.all(np.isfinite(nH) & (nH > 0))
            or not 0 < dt < np.inf or not 0 <= helium < np.inf or not 0 < rtol < 1):
        raise ValueError("Check gas and spectrum dimensions, positive nH and dt, helium and rtol")
    volume = volumes(edges)[:, None]
    abundance = nH[:, None]*[1., helium, helium]
    excess = sigma * np.maximum(energy - THRESHOLD[:, None], 0.) * EV

    def advance(old, duration):
        trial = old
        for iteration in range(80):
            electron = electron_density(trial, nH, helium)[:, None]
            lower = abundance * trial[:, LOWER]
            kappa = lower @ sigma
            field = transport(edges, kappa, stars, shells, rays=rays)
            photo = (field.path.sum(axis=0)/volume) @ sigma.T
            forward = duration * (photo + electron*impact)
            reverse = duration * electron*recombine
            new = _backward(old, forward, reverse)
            next_e = electron_density(new, nH, helium)[:, None]
            change = abs(new-trial)
            if (np.all(change <= rtol * np.maximum(new, 1.e-20))
                    and np.all(abs(next_e-electron) <= rtol*next_e)):
                # A small fraction error can upset charge balance if each
                # atom ionizes and recombines many times in a step.
                error = forward*change[:, LOWER] + reverse*change[:, UPPER]
                gross = forward*new[:, LOWER] + reverse*new[:, UPPER]
                if np.all(error <= rtol + 32*np.finfo(float).eps*gross):
                    break

            # Fast recombination can make successive guesses oscillate.
            # Damp falling electron densities halfway in log space before
            # making the next trial. Always test the undamped residual above.
            if np.any(next_e < electron):
                mid = np.sqrt(electron) * np.sqrt(np.minimum(electron, next_e))
                new = _backward(old, duration*(photo + mid*impact), duration*mid*recombine)
            trial = new
        else:
            return None
        # Every count and energy below uses the same absorbed packets.
        path = field.path * duration
        ionized = (path @ sigma.T) * lower
        return new, dict(flux=path/volume, escaped=field.escaped*duration,
                         absorbed=(path*kappa).sum(axis=1), photoionized=ionized,
                         heat=((path @ excess.T)*lower).sum(axis=-1),
                         collisional=volume*lower*(duration*electron*impact),
                         recombined=volume*abundance*trial[:, UPPER]*reverse,
                         steps=1, iterations=iteration+1)

    total = {}
    todo = [dt]
    while todo:
        duration = todo.pop()
        result = advance(x, duration)
        if result is None:
            if duration <= dt/4096:
                raise RuntimeError("Ionization and opacity failed to converge. Shorten the radiation timestep.")
            todo.extend([duration/2, duration/2])
            continue
        x, counts = result
        for name, value in counts.items():
            total[name] = total.get(name, 0) + value

    total["fractions"] = x
    total["ne"] = electron_density(x, nH, helium)
    total["flux"] /= dt
    total["photo_rate"] = total["flux"] @ sigma.T
    total["ionization_energy"] = total["photoionized"] @ (THRESHOLD*EV)
    stellar = stars if stars.ndim == 1 else stars.sum(axis=0)
    total["emitted"] = dt*np.stack((stellar, shells.sum(axis=0)))
    return total
