"""Comoving graphite and olivine populations in cgs units."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ..radiation.atoms import EV, M_H
from .optics import DENSITY, Optics, default_optics


class GrainState(NamedTuple):
    """Additive quantities [..., cohort], transported with the owning phase."""

    mass: jnp.ndarray     # g
    number: jnp.ndarray   # grain count


class GrainModel(NamedTuple):
    material: np.ndarray    # 0 graphite, 1 silicate
    size: np.ndarray        # seed radii [cm]
    density: np.ndarray     # solid density [g/cm³]
    seed_weight: np.ndarray # share of available material condensed per cohort
    nuclei: np.ndarray      # [cohort, element] nuclei per gram of solid
    atomic_mass: np.ndarray # [element] g per nucleus
    yield_index: np.ndarray # identifier of the sputtering law
    sputter: np.ndarray
    sticking: np.ndarray
    optics: Optics
    photon: np.ndarray      # [group] erg
    fuv: np.ndarray         # group indices
    pe: float
    cooling: float
    ir_kappa: float         # cm²/g of solid at 500 μm
    ir_beta: float
    edges: np.ndarray | None = None  # fixed radius bins [cm] for mixed populations
    charging: tuple | None = None   # optional charge-selective graphite accretion


def grains(model, mass, size=None):
    """Make grain counts from the solid mass [g] assigned to each cohort.

    Use the seed radii unless size [cm] is supplied. Occupied cohorts
    require positive radii. Seed from gas with seed() for depletion.
    """
    a = model.size if size is None else size
    a, mass, density = jnp.broadcast_arrays(a, mass, model.density)
    unit = (4.*jnp.pi/3.)*density*jnp.where(mass > 0., a, 1.)**3
    return GrainState(mass, mass/unit)


def radius(model, state):
    """Volume-mean radius [cm] of each cohort. Empty cohorts return zero."""
    active = (state.number > 0.) & (state.mass > 0.)
    volume = state.mass/(model.density*jnp.where(active, state.number, 1.))
    a = jnp.cbrt((3./(4.*jnp.pi))*jnp.where(active, volume, 1.))
    return jnp.where(active, a, 0.)


def _radii(sizes):
    if isinstance(sizes, (int, np.integer)):
        # Gauss–Legendre in log a. For dn/da ∝ a^-3.5, dM/dln a ∝ √a.
        x, w = np.polynomial.legendre.leggauss(sizes)
        a = 5.e-7 * 50.**((x+1.)*.5)
        w *= np.sqrt(a)
    else:
        a = np.asarray(sizes, float)
        if (a.ndim != 1 or not a.size or not np.isfinite(a).all()
                or np.any(a <= 0.) or np.any(np.diff(a) <= 0.)):
            raise ValueError("Need increasing positive grain radii in cm")
        w = np.ones_like(a)
    return a, w/w.sum()


def mixture(net, *, sizes=4, mixing=False, small_bins=0, depletion=(.3, .9),
            optics=None, pe=1., cooling=1., sputter=1., sticking=1.,
            ir_kappa=1.8, ir_beta=1.95, atomic_weight=None):
    """Make a dust model for a radhydro plasma with carbon or Mg, Fe, Si and O.

    Graphite and MgFeSiO₄ require every constituent in the network. An
    integer sizes samples an MRN law on 0.005–0.25 μm. A vector in cm
    specifies equal seed mass at each radius. Turn on mixing to resolve
    the spread of radii during continuous injection. Use small_bins to
    subdivide the interval below the smallest seed. Depletion gives the
    fraction of the limiting element initially in solids for each material.
    See docs/dust.md for the controls and accuracy limits.
    """
    z = np.bincount(net.element)-1
    formula = ({6: 1}, {8: 4, 12: 1, 14: 1, 26: 1})
    present = set(z[np.asarray(net.nuclei) > 0.])
    materials = [m for m, f in enumerate(formula) if present.issuperset(f)]
    if not materials:
        raise ValueError("Dust requires C or all of O, Mg, Si and Fe")
    if atomic_weight is None:
        atomic_weight = getattr(net, "atomic_weight", None)
    if atomic_weight is None:
        # Only refractory masses enter grain evolution on legacy networks.
        atomic_weight = np.where(z == 26, 56., np.where(z == 1, 1., 2.*z))
    atom = M_H*np.asarray(atomic_weight, float)
    if atom.shape != z.shape or not np.all(np.isfinite(atom) & (atom > 0.)):
        raise ValueError("Need positive atomic weights in units of the hydrogen mass")

    size, weight = _radii(sizes)
    if small_bins:
        if not (mixing and isinstance(small_bins, (int, np.integer)) and small_bins > 0):
            raise ValueError("Extra size bins need mixing=True and a positive integer")
        small = size[0]*np.arange(1, small_bins+1)/(small_bins+1)
        size, weight = np.r_[small, size], np.r_[np.zeros(small_bins), weight]
    material = np.repeat(materials, size.size)
    formula_unit = np.array([[f.get(k, 0) for k in z] for f in formula])[material]
    nuclei = formula_unit/(formula_unit @ atom)[:, None]

    def pair(value, name, maximum=np.inf):
        x = np.broadcast_to(np.asarray(value, float), (2,))
        if not np.all(np.isfinite(x) & (x >= 0.) & (x <= maximum)):
            raise ValueError(f"Invalid {name} for graphite or silicate")
        return x[material]

    seed_weight = pair(depletion, "depletion", 1.)*np.tile(weight, len(materials))
    sputter = pair(sputter, "sputter")
    sticking = pair(sticking, "sticking", 1.)
    if not (0. <= pe <= 1. and 0. <= cooling < np.inf
            and 0. < ir_kappa < np.inf and 0. <= ir_beta < np.inf):
        raise ValueError("Check dust heating, cooling and infrared parameters")
    photon = np.asarray(net.photon)
    fuv = np.flatnonzero((photon >= 6.*EV) & (photon < 13.6*EV))
    if optics is None:
        optics = default_optics(photon)
    else:
        optics = Optics(*(np.asarray(v, float) for v in optics))
        a, qa, qs, qt = optics
        if (a.ndim != 1 or not a.size or np.any(a <= 0.) or np.any(np.diff(a) <= 0.)
                or qa.ndim != 3 or qa.shape[0] != a.size or qa.shape[1] <= max(materials)
                or qa.shape[2] != photon.size or qs.shape != qa.shape or qt.shape != qa.shape
                or any(not np.all(np.isfinite(v) & (v >= 0.)) for v in optics)
                or np.any(qt > 2.*qs)):
            raise ValueError("Expected grain optics on [radius, material, photon group]")
    return GrainModel(material, np.tile(size, len(materials)),
                      np.array(DENSITY)[material], seed_weight, nuclei, atom,
                      material+1, sputter, sticking, optics, photon, fuv,
                      float(pe), float(cooling), float(ir_kappa), float(ir_beta),
                      np.r_[0., size] if mixing else None)
