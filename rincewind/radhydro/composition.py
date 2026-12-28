"""Reference gram equivalents, hot-source abundances and element budgets."""

from collections.abc import Mapping

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import M_H
from . import matter


def mass_fractions(net):
    """Grams of each element in one gram of the reference mixture."""
    return M_H*net.nuclei*net.atomic_weight


def ejecta(net, enrichment):
    """Convert metal/H number ratios relative to the plasma to factors per gram."""
    if enrichment is None:
        return None
    if not isinstance(enrichment, Mapping):
        raise ValueError("Supply enrichment as {atomic number: metal/H multiplier}")
    Z = np.bincount(net.element)-1
    factors = np.ones(len(Z))
    for z, factor in enrichment.items():
        if (not isinstance(z, (int, np.integer)) or z < 3 or z not in Z
                or net.nuclei[Z == z] <= 0.):
            raise ValueError("Enrichment needs a metal with positive reference abundance")
        if np.ndim(factor) or np.asarray(factor).dtype.kind not in "iuf" or not 0. <= factor < np.inf:
            raise ValueError("Metal/H multipliers must be finite and nonnegative")
        factors[Z == z] = factor
    if np.all(factors == 1.):
        return None
    if net.atomic_weight is None:
        raise ValueError("Enrichment requires atomic weights")
    return factors/(factors @ mass_fractions(net))


def variable(p):
    """Can gas-phase abundances differ from the reference mixture?"""
    return (p.medium is not None and p.medium.grains is not None) or p.enrichment is not None


def hydrogen(p, density, x):
    """H nuclei per cm³, including any paired hydrogen."""
    n = density*p.plasma.nuclei[0]
    if p.enrichment is not None and p.medium is not None and p.medium.molecular is not None:
        return n*(x[..., :2].sum(-1)+x[..., -1])
    return n if p.enrichment is None else n*x[..., :2].sum(-1)


def masses(p, carriers):
    """Grams of each element in ions and grains together."""
    grains = None if p.medium is None else p.medium.grains
    return matter.elements(p.plasma, grains, carriers)*mass_fractions(p.plasma)


def residual(p, model, s):
    """Element masses [g] against prescribed initial and source compositions."""
    now = s.ions.sum(0)
    if s.medium is not None:
        cold = matter.layers(s.medium.cold[..., 5:], model.layers)
        now = jnp.concatenate((now, s.medium.grains.sum(0))) + cold[..., :-1].sum((0, 1, 2))
    hot = s.source[3]
    reference = s.initial[0]+(s.source[0]-hot)
    supplied = (reference+hot*p.enrichment)*mass_fractions(p.plasma)
    return masses(p, now)+s.element_out.sum(0)-supplied
