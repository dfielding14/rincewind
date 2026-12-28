"""Density-dependent radiation from the ground terms of gas-phase ions."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import K_B


class Lines(NamedTuple):
    """Transitions 10, 20, 21. Colliders electron, H I, He I, optionally H₂."""

    index: np.ndarray
    A: np.ndarray          # [ion, transition] s^-1
    energy: np.ndarray     # [ion, transition] erg
    ratio: np.ndarray      # upper / lower statistical weight
    rates: np.ndarray      # [temperature, ion, transition, collider] cm^3/s
    reference: np.ndarray  # [temperature, ion, collider] erg cm^3/s already counted


def prepare(net, data):
    """Check a line table on the cold end of the plasma's temperature grid.

    Input T is in K. Reference powers must come from direct excitation
    outside the photon bands. Both recombination and the bands survive.
    For two levels set A20 = 1 and zero all other entries involving level 2.
    """
    from .tables import checked

    T, index = np.asarray(data["T"]), np.asarray(data["index"])
    if (T.ndim != 1 or not 2 <= T.size <= len(net.logT)
            or not np.allclose(T, 10.**net.logT[:T.size], rtol=1.e-10, atol=0.)):
        raise ValueError("Line temperatures must match the first plasma knots")
    if (index.ndim != 1 or not index.size or index.dtype.kind not in "iu"
            or np.unique(index).size != index.size
            or np.any((index < 0) | (index >= len(net.weight)))):
        raise ValueError("Supply distinct ion indices in plasma order")
    if len(net.nuclei) < 2 or net.members[:, 1].sum() != 3:
        raise ValueError("Line collider indices require He after H")

    shape = len(index), 3
    A, E, g = [checked(data[k], shape, k) for k in ("A", "dE", "g")]
    k = checked(data["k"], (T.size, *shape, 3), "downward collision coefficients")
    ref = checked(data["reference"], (T.size, *shape), "reference line powers")
    if np.any(A[:, 0] == 0.) or np.any(A[:, 1:].sum(axis=1) == 0.):
        raise ValueError("Each excited level needs a decay path")
    if np.any(E >= np.min(net.photon)):
        raise ValueError("Fine-structure lines must be below the photon groups")
    third = E[:, 1] > 0.
    if (np.any(E[:, 0] == 0.) or np.any(g[:, 0] == 0.)
            or np.any(E[third, 2] == 0.) or np.any(g[third, 1:] == 0.)
            or not np.allclose(E[third, 1], E[third, 0]+E[third, 2], atol=0.)
            or not np.allclose(g[third, 1], g[third, 0]*g[third, 2])
            or np.any(E[~third, 2]) or np.any(g[~third, 1:]) or np.any(k[:, ~third, 1:])):
        raise ValueError("Check level energies and statistical weights")

    power = net.power[:T.size, index]
    band = net.bands[:T.size, index] @ net.photon
    cost = np.diff(net.binding, prepend=0.)/np.where(net.weight > 0., net.weight, 1.)
    capture = net.alpha[:T.size, index]*cost[index]
    if np.any(ref[..., 0] + np.maximum(capture, band) > (1.+1.e-12)*power):
        raise ValueError("Reference subtraction consumes capture or transported power")
    budget = np.zeros((T.size, len(net.weight), 2))
    if net.neutral_lines is not None:
        partner, target, loss = net.neutral_lines
        budget[:, target, partner//2] = loss[:T.size]
    if np.any(ref[..., 1:] > (1.+1.e-12)*budget[:, index]):
        raise ValueError("Include matching H I and He I excitation powers")
    return Lines(index, A, E, g, k, ref)


def _oxygen_h2(T):
    """O I downward rates [cm³/s] at T [K] for ortho/para H₂ = 3.

    Interpolate eight rounded spin averages of the corrected Lique et al.
    (2018) rates at https://home.strw.leidenuniv.nl/~moldata/O.html.
    Hold the endpoint rates outside the tabulated range.
    """
    knots = [10, 40, 110, 220, 450, 890, 5010, 8000]
    rates = [[1.290, 1.467, 1.795, 2.187, 2.762, 3.554, 6.867, 7.969],
             [.693, .960, 1.292, 1.625, 2.072, 2.783, 6.626, 8.011],
             [.02006, .02717, .03717, .04974, .07446, .1207, .4836, .6558]]
    logk = [np.interp(np.log(T), np.log(knots), q) for q in np.log(rates)]
    return 1.e-10*np.exp(logk).T


def molecular(net):
    """Add H₂ excitation of the C II and O I ground terms before pairing.

    Use a fixed ortho fraction of 0.75. The original atomic loss table
    has no H₂ contribution to subtract. Other ions retain atomic rates.
    """
    from . import cii

    lines = net.fine_structure
    if lines is None:
        return None
    T = 10.**net.logT[:len(lines.rates)]
    k = np.zeros_like(lines.rates[..., 0])
    for i, target in enumerate(lines.index):
        stages = np.flatnonzero(net.element == net.element[target])
        ion = len(stages)-1, target-stages[0]  # atomic number and charge
        if ion == (6, 1):
            k[:, i, 0] = cii.collisions(T, 0., 0., 1., ortho=.75)
        elif ion == (8, 0):
            k[:, i] = _oxygen_h2(T)*(lines.energy[i] > 0.)
    return lines._replace(rates=np.concatenate((lines.rates, k[..., None]), axis=-1),
                          reference=np.pad(lines.reference, ((0, 0), (0, 0), (0, 1))))


def populations(up, down):
    """Equilibrium fractions in levels 0, 1, 2, from total rates [s^-1]."""
    r01, r02, r12 = jnp.moveaxis(up, -1, 0)
    r10, r20, r21 = jnp.moveaxis(down, -1, 0)
    # Each term connects both other levels to the selected level.
    p0 = r10*(r20+r21) + r12*r20
    p1 = r01*(r20+r21) + r02*r21
    p2 = r02*(r10+r12) + r01*r12
    return jnp.stack((p0, p1, p2), axis=-1)/(p0+p1+p2)[..., None]


def collisions(lines, T, at, colliders):
    """Upward and downward rates [s⁻¹] and power in the original table."""
    i, w = at

    def sample(values):
        a = jnp.asarray(values)
        weight = w.reshape((-1,)+(1,)*(a.ndim-1))
        return (1.-weight)*a[i] + weight*a[i+1]

    down = jnp.einsum("zitc,zc->zit", sample(lines.rates), colliders)
    up = down*lines.ratio*jnp.exp(-lines.energy/(K_B*T[:, None, None]))
    reference = jnp.einsum("zic,zc->zi", sample(lines.reference), colliders)
    return up, down, reference


def radiation(lines, T, at, colliders):
    """Optically thin powers [zone, ion, transition] and reference [zone, ion].

    Units are erg/s per gas-phase ion. Supply physical collider densities
    [zone, collider] in cm^-3 and charge.interval weights on the line grid.
    """
    up, down, reference = collisions(lines, T, at, colliders)
    p = populations(up, down+lines.A)
    power = p[..., (1, 2, 2)]*lines.A*lines.energy
    return power, reference


def conditions(net, at, number, ne):
    """Line grid and colliders. Taper the last interval if the plasma extends hotter."""
    lines = net.fine_structure
    i, w = at
    last = len(lines.rates)-2
    taper = jnp.ones_like(w)
    if len(net.logT) > len(lines.rates):
        taper = jnp.clip(last+1-i-w, 0., 1.)
    i = jnp.minimum(i, last)
    logT = jnp.asarray(net.logT)
    T = 10.**((1.-w)*logT[i] + w*logT[i+1])
    colliders = (ne, number[:, 0], number[:, 2])
    if lines.rates.shape[-1] == 4:
        colliders += (number[:, -1],)  # last carrier already counts molecules/cm³
    return T, (i, w), jnp.stack(colliders, axis=-1), taper


def correction(net, at, number, ne):
    """Change to bolometric loss [erg/cm³/s] at physical densities [cm^-3]."""
    lines = net.fine_structure
    if lines is None or ne is None:
        return 0.
    T, at, colliders, taper = conditions(net, at, number, ne)
    power, reference = radiation(lines, T, at, colliders)
    delta = power.sum(axis=-1) - reference
    return taper*jnp.sum(number[:, lines.index]*delta, axis=-1)
