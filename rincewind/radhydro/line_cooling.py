"""Optically thin ground-term cooling on an isobaric CIE trajectory.

At each temperature, collisional rates are linear in hydrogen and electron
density. The unnormalized two- or three-level populations are quadratic.
Tabulating their coefficients retains the pressure and metal depletion of
each parcel without adding a pressure axis. H and He stay in the gas.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import charge, fine


class Lines(NamedTuple):
    hydrogen: float                # H nuclei per gram
    element: np.ndarray            # element of each target ion
    coefficients: np.ndarray       # [10, ion, temperature]


@jax.jit
def _rates(net, knots):
    """Rates for unit H nucleus density and unit electron density separately."""
    at = charge.interval(net.logT, 10.**knots)
    zero = jnp.zeros((len(knots), len(net.weight)))
    x = charge.advance(net, zero+(net.electrons == 0.), jnp.ones_like(knots),
                       at, (zero, zero), charge.STEADY)
    n = x*net.weight
    T, at, atoms, taper = fine.conditions(net, at, n/net.nuclei[0], jnp.zeros_like(knots))
    electrons = jnp.zeros_like(atoms).at[:, 0].set(1.)
    lines = net.fine_structure
    return (taper[:, None]*n[:, lines.index], fine.collisions(lines, T, at, atoms),
            fine.collisions(lines, T, at, electrons))


def _product(a, b):
    """Multiply linear rates in the basis 1, h, e, h², h e, e²."""
    x, y, z = a
    u, v, w = b
    return np.stack((x*u, x*v+y*u, x*w+z*u, y*v, y*w+z*v, z*w))


def _coefficients(lines, atoms, electrons, weight):
    """Expand the same stationary level balance as fine.populations."""
    A = np.broadcast_to(lines.A, atoms[0].shape)
    u10, u20, u21 = np.moveaxis(np.stack((np.zeros_like(A), atoms[0], electrons[0])), -1, 0)
    d10, d20, d21 = np.moveaxis(np.stack((A, atoms[1], electrons[1])), -1, 0)
    p0 = _product(d10, d20+d21) + _product(u21, d20)
    p1 = _product(u10, d20+d21) + _product(u20, d21)
    p2 = _product(u20, d10+u21) + _product(u10, u21)
    L10, L20, L21 = (lines.A*lines.energy).T
    denominator = p0+p1+p2
    power = (p1*L10+p2*(L20+L21))*weight
    # The power has no constant term. Scale the denominator to start at one.
    coeff = np.concatenate((power[1:], denominator[1:]))/denominator[0]
    return coeff.transpose(0, 2, 1)


def prepare(net, grid):
    """Remove the reference line losses and tabulate their positive replacement."""
    lines = net.fine_structure
    if lines is None:
        raise ValueError("Capture lines require fine_structure data")
    if getattr(grid, "lines", None) is not None:
        raise ValueError("Capture line cooling is already included")
    count = np.searchsorted(grid.logT, net.logT[len(lines.rates)-1], side="right")
    weight, atoms, electrons = jax.device_get(_rates(net, grid.logT[:count]))
    H = net.nuclei[0]

    def remove(values, reference):
        out = np.array(values)
        part = (weight*reference) @ net.members[lines.index]
        if np.any(part > (1.+1.e-12)*out[:count]):
            raise ValueError("Line reference exceeds the equilibrium loss")
        out[:count] = np.maximum(out[:count]-part, 0.)
        return out

    grid = grid._replace(power=remove(grid.power, electrons[2]),
                         neutral=remove(grid.neutral, atoms[2]*H))
    coeff = _coefficients(lines, atoms, electrons, weight*H)
    return grid, Lines(H, net.element[lines.index], coeff)


def _terms(lines, pressure, theta, electrons, abundance):
    """H density and coefficients of the density-dependent loss per ρ²."""
    k = lines.coefficients.shape[-1]
    H = 1. if abundance is None else abundance[..., 0, None, None]
    hydrogen = H*lines.hydrogen
    n = hydrogen*jnp.asarray(pressure)[..., None, None]/theta[..., None, :k]
    x = electrons[..., None, :k]/hydrogen

    def coefficients(c):
        # Divide each nonconstant quadratic by n, using x = n_e / n_H.
        h, e, hh, he, ee = c
        return h+x*e, hh+x*(he+x*ee)

    a, b = coefficients(lines.coefficients[:5])
    c, d = coefficients(lines.coefficients[5:])
    weight = 1. if abundance is None else H*abundance[..., lines.element, None]
    return n, a, b, c, d, weight


def emission(lines, pressure, theta, electrons, abundance=None, *, ceiling=False):
    """Replacement power per ρ² [erg cm³/g²/s] along each parcel's path.

    Supply thermal pressure [erg/cm³], P/ρ and electrons per gram at each
    temperature. Abundances are gas fractions relative to the input mixture.
    With ceiling=True, bound each line over all lower gas pressures.
    """
    k = lines.coefficients.shape[-1]
    n, a, b, c, d, weight = _terms(lines, pressure, theta, electrons, abundance)

    def evaluate(y):
        return (a+y*b)/(1.+y*(c+y*d))

    power = evaluate(n)
    if ceiling:
        # For nonnegative coefficients, the derivative changes sign
        # at most once. Its numerator is b-ac-2ad*n-bd*n².
        delta = jnp.maximum(0., b-a*c)
        root = a*d+jnp.sqrt((a*d)**2+b*d*delta)
        peak = jnp.minimum(n, delta/jnp.where(root > 0., root, 1.))
        power = jnp.maximum(power, jnp.maximum(a, evaluate(peak)))
    if abundance is not None:
        power *= weight
    total = power.sum(-2)
    hot = jnp.zeros((*total.shape[:-1], theta.shape[-1]-k))
    return jnp.concatenate((total, hot), -1)


def quenching_bound(lines, rho, power, electrons, abundance):
    """Upper bound q² L + (1-q²) R on the loss at reduced density q rho."""
    residual = np.zeros_like(power)
    if lines is None:
        return power, residual
    k = lines.coefficients.shape[-1]
    terms = _terms(lines, 1., 1./rho, electrons, abundance)
    n, a, b, c, d, w = map(np.asarray, terms)
    if any(np.any(x < 0.) for x in (n, a, b, c, d, w)):
        raise ValueError("Quenching bound needs nonnegative rate coefficients")
    v = n*(c+n*d)
    light = rho[:k]**2*w*(a+n*b)/(1.+v)
    reference = power.copy()
    reference[:k] = np.maximum(reference[:k], light.sum(0))
    residual[:k] = np.sum(light*v/(1.+v), axis=0)
    return reference, residual


def variable_density(lines, enthalpy, rho, power, electrons, abundance=None):
    """Return a volumetric cooling function for one steady layer (NumPy).

    At each enthalpy knot, reevaluate collisional quenching at the given
    fraction of the reference density. Interpolate the resulting powers.
    """
    k = lines.coefficients.shape[-1]
    terms = _terms(lines, 1., 1./rho, electrons, abundance)
    n, a, b, c, d, weight = map(np.asarray, terms)
    scale = weight*rho[:k]**2
    # Last column is zero for temperatures above the line table.
    a, b, c, d = (np.pad(x, ((0, 0), (0, 1)))
                  for x in (a*scale, b*n*scale, c*n, d*n*n))
    other = power.copy()
    other[:k] -= ((a+b)/(1.+c+d)).sum(0)[:k]
    other = np.maximum(0., other)

    def cooling(h, density):
        i = np.searchsorted(enthalpy, h).clip(1, len(enthalpy)-1)
        t = (h-enthalpy[i-1])/(enthalpy[i]-enthalpy[i-1])
        x = density/((1.-t)*rho[i-1]+t*rho[i])

        def at(index):
            j = np.minimum(k, index)
            line = (a[:, j]+x*b[:, j])/(1.+x*(c[:, j]+x*d[:, j]))
            return other[index]+line.sum(axis=0)

        return x**2*((1.-t)*at(i-1)+t*at(i))

    return cooling
