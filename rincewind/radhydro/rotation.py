"""Thermal rotation and optically thin quadrupole emission of cold H₂."""

from typing import NamedTuple

import numpy as np

from ..radiation.atoms import K_B

# Roueff et al. (2019), Table 2, v=0. Infer J=0,1 from the S(0), S(1)
# wavenumbers and upper levels measured from the two-atom threshold.
# https://users.fuw.edu.pl/~krp/papers/H2AA19v3.pdf#page=4
HC = 6.62607015e-27*2.99792458e10
D0 = HC*36118.069526                # erg to dissociate v=0, J=0
ENERGY = HC*np.array([0., 118.486813, 354.373130, 705.518838,
                      1168.797433, 1740.189523, 2414.896980, 3187.470459])
A = np.array([2.943e-11, 4.761e-10, 2.755e-9, 9.836e-9, 2.643e-8, 5.879e-8])
J = np.arange(len(ENERGY))
WEIGHT = (2*J+1)*np.where(J % 2, 3, 1)
POWER = np.r_[0., 0., A*(ENERGY[2:]-ENERGY[:-2])]  # erg/s in J → J−2


class Rotation(NamedTuple):
    energy: np.ndarray    # erg/H₂ above v=0, J=0
    capacity: np.ndarray  # d(energy)/dT, erg/K/H₂
    cooling: np.ndarray   # erg/s/H₂
    ortho: np.ndarray     # fraction of molecules with odd J


def _ladder(T, states):
    e = ENERGY[states]
    x = (e-e[0])/(K_B*T[..., None])
    p = WEIGHT[states]*np.exp(-x)
    p /= p.sum(axis=-1, keepdims=True)
    mean = (p*x).sum(axis=-1, keepdims=True)
    capacity = K_B*(p*(x-mean)**2).sum(axis=-1)
    return Rotation(p @ e, capacity, p @ POWER[states], p @ (J[states] % 2))


def thermal(T, ortho=None):
    """Rotation per H₂ at T [K]. Inputs broadcast.

    None equilibrates nuclear spins. A specified ortho fraction freezes
    that fraction and equilibrates even and odd J separately. The J=1
    offset contributes to energy in both cases. Add energy − D0 to the
    translational enthalpy per molecule for a two-atom energy reference.

    Use in dense, shielded gas below 300 K. Only v=0, J≤7 are included.
    Cooling assumes collisionally thermalized levels, negligible incident
    radiation and no line trapping. J=1 has no quadrupole decay to J=0.
    """
    T = np.asarray(T, float)
    if np.any(~np.isfinite(T) | (T <= 0.)):
        raise ValueError("Need positive finite gas temperature")
    if ortho is None:
        return _ladder(T, slice(None))
    T, ortho = np.broadcast_arrays(T, np.asarray(ortho, float))
    if np.any(~np.isfinite(ortho) | (ortho < 0.) | (ortho > 1.)):
        raise ValueError("Need ortho fraction between zero and one")
    even = _ladder(T, slice(0, None, 2))
    odd = _ladder(T, slice(1, None, 2))
    return Rotation(*((1.-ortho)*p + ortho*o for p, o in zip(even[:3], odd[:3])), ortho)
