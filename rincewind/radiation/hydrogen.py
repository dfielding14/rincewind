"""Hydrogen radiative recombination in dilute gas. See docs/hydrogen-lines.md."""

from typing import NamedTuple

import numpy as np
from scipy.special import exp1, gammaln

from .atoms import K_B, M_H

# Gaussian cgs, with the reduced electron mass for neutral hydrogen.
_C = 2.99792458e10
_HBAR = 1.054571817e-27
_ALPHA = 7.2973525693e-3
_ME = 9.1093837e-28
_MU = _ME / (1 + _ME / M_H)
_A0 = _HBAR / (_MU * _C * _ALPHA)
_RY = _MU * (_C * _ALPHA)**2 / 2

ENERGY = _RY * np.array([3/4, 1/4 - 1/9, 1/4 - 1/16, 1/4 - 1/25])  # erg


class Cascade(NamedTuple):
    """Coefficients in cm³/s. Line order is Lyα, Hα, Hβ, Hγ."""

    captures: np.ndarray  # Direct captures into n=1,2,... in both cases
    photons: np.ndarray   # Expected emission from those captures [shell, line]
    tail: float           # Estimated captures above the last resolved shell

    @property
    def alpha_b(self):
        """Estimated total capture coefficient into excited shells."""
        return self.captures[1:].sum() + self.tail

    @property
    def rates(self):
        """Effective photon coefficients including estimated high-shell emission."""
        count = max(4, len(self.captures) // 8)
        probability = self.photons[-count:].sum(0) / self.captures[-count:].sum()
        return self.photons.sum(0) + self.tail * probability


def _dipoles(m, energy, seed):
    """Squared radial integrals to shell m. Upper energy is in Rydbergs.

    Descend in angular momentum using logarithms. Tiny initial integrals
    can lead to appreciable contributions at low angular momentum.
    """
    size = (m + 1, len(energy))
    plus = np.full(size, -np.inf)   # Upper l and lower l-1
    minus = np.full(size, -np.inf)  # Upper l-1 and lower l
    plus[m] = seed
    b = .5 * np.log1p(m*m*energy) - np.log(m)
    a = -np.inf
    for l in range(m-1, 0, -1):
        v, w = b + plus[l+1], a + minus[l+1]
        b = .5 * np.log1p(l*l*energy) - np.log(l)
        a = .5 * np.log1p(-(l/m)**2) - np.log(l)
        g = np.log(2*l + 1)
        plus[l] = np.logaddexp(g+v, w) - np.log(2*l) - a
        minus[l] = np.logaddexp(v, g+w) - np.log(2*l) - b
    return np.exp(2*plus), np.exp(2*minus)


def _decays(m, n):
    """Einstein A coefficients to shell m, indexed by upper shell and branch."""
    energy = -1 / n**2
    seed = ((m+2)*np.log(4*m*n) - np.log(4)
            + .5*(gammaln(n+m+1) - gammaln(n-m) - gammaln(2*m))
            + (n-m-2)*np.log(n-m) - (n+m+2)*np.log(n+m))
    plus, minus = _dipoles(m, energy, seed)
    omega = (_RY/_HBAR) * (energy + 1/m**2)
    rate = (4/3) * _ALPHA * (_A0/_C)**2 * omega**3
    l = np.arange(1, m+1)[:, None]
    return (rate*plus[1:]*l/(2*l+1)).T, (rate*minus[1:]*l/(2*l-1)).T


def _cross_sections(n, energy):
    """Photoionization cross sections times 2l+1, for electron energies in Ry."""
    k = np.sqrt(energy)
    l = np.arange(n)[:, None]
    scale = np.log1p((l+1)**2 * energy).sum(0)
    seed = ((n+2)*np.log(4*n) + .5*(np.log(np.pi/2) - gammaln(2*n)) - np.log(4)
            + .5*(scale - np.log(-np.expm1(-2*np.pi/k)))
            - 2*np.arctan(n*k)/k - (n+2)*np.log1p(n*n*energy))
    plus, minus = _dipoles(n, energy, seed)
    sigma = (4*np.pi/3) * _A0**2 * _ALPHA * (energy + 1/n**2)
    return sigma * ((l+1)*plus[1:] + l*minus[:-1])


def _capture(n, kt, nodes, weights):
    """Integrate the Milne relation over log photon energy through 60 kT."""
    scale = kt*n*n/_RY
    half = .5*np.log1p(60*scale)
    x = (1+nodes)*half
    electron = np.expm1(x) / n**2
    photon = _RY * (1/n**2 + electron)
    w = photon**2 * weights*half * np.exp(x - electron*_RY/kt) / scale
    factor = np.sqrt(8/(np.pi*kt)) / (_MU**1.5 * _C**2)
    return factor * (_cross_sections(n, electron) @ w)


def _tail(n, kt):
    """Integral of the Kramers shell coefficient from n+1/2 to infinity."""
    scale = (64/3) * np.sqrt(np.pi/3) * _ALPHA**4 * _C * _A0**2
    x = _RY / (kt * (n+.5)**2)
    return .5 * scale * np.sqrt(_RY/kt) * (np.exp(x)*exp1(x) + np.log(x) + np.euler_gamma)


def _mixing(n, kt, protons, loss, nodes, weights):
    """PSM20 proton collision rates l → l+1 and back, in s⁻¹."""
    l = np.arange(1., n)
    mass = M_H / 2
    dipole = 6*n**2*l*(n**2 - l*l) / (2*l+1)
    area = 2 * _A0**2 * (mass/_MU) * (_RY/kt) * dipole
    debye = kt / (4*np.pi*protons*_ALPHA*_HBAR*_C)  # squared radius
    lifetime = 1 / loss[1:]
    # Integrate over speed in units of the thermal speed. Both cutoffs
    # limit the maximum impact parameter at each speed.
    speed = .5*np.sqrt(60)*(1+nodes)
    u = speed**2
    cutoff = np.minimum(debye, (.72*lifetime[:, None])**2 * (2*kt/mass) * u)
    z = u*cutoff / area[:, None]
    factor = (2/3)*np.minimum(z, 1)**1.5 + np.log(np.maximum(z, 1))
    thermal = factor @ (weights*np.sqrt(60)*speed*np.exp(-u))
    # Resolved downward rates use P1=1/4. Obtain upward rates by reciprocity.
    down = protons*np.sqrt(8*kt/(np.pi*mass)) * (np.pi/4)*area*thermal
    return down*(2*l+1)/(2*l-1), down


def _redistribute(loss, source, up, down):
    """Backward equation for each line. Eliminate neighboring l states.

    Keep radiative losses separate from collision rates to avoid cancellation
    when collisions are much faster than decay.
    """
    a, b = loss.copy(), source.copy()
    for l in range(len(up)):
        w = down[l] / (a[l]+up[l])
        a[l+1] += w*a[l]
        b[l+1] += w*b[l]
    b[-1] /= a[-1]
    for l in range(len(up)-1, -1, -1):
        b[l] = (b[l]+up[l]*b[l+1]) / (a[l]+up[l])
    return b


def recombination(temperature, case="B", protons=0., shells=96, samples=40):
    """Calculate Lyα and the first three Balmer lines from spontaneous captures.

    Supply one temperature in K. Case B recycles higher Lyman lines locally.
    Optional proton density in cm⁻³ enables approximate angular momentum
    redistribution within n ≥ 3, assuming equal electron and proton densities.
    The default is collisionless. Multiply rates by electron and proton
    densities for photons per volume per second, then by ENERGY for power.
    Increase shells and samples independently to check convergence.
    """
    if np.ndim(temperature) or not 10 <= temperature <= 1.e4:
        raise ValueError("Need one temperature from 10 to 10,000 K")
    if np.ndim(protons) or not 0 <= protons <= 100:
        raise ValueError("Need a proton density from 0 to 100 cm⁻³")
    if case not in ("A", "B"):
        raise ValueError("Select case A or B")
    if not isinstance(shells, (int, np.integer)) or not 16 <= shells <= 512:
        raise ValueError("Resolve 16 to 512 shells")
    if not isinstance(samples, (int, np.integer)) or not 16 <= samples <= 256:
        raise ValueError("Use 16 to 256 quadrature samples")

    kt = K_B * float(temperature)
    nodes, weights = np.polynomial.legendre.leggauss(samples)
    captures = np.empty(shells)
    photons = np.zeros((shells, 4))
    loss = np.zeros((shells+1, shells))
    source = np.zeros((shells+1, shells, 4))
    ground = _decays(1, np.arange(2., shells+1))[0][:, 0]
    captures[0] = _capture(1, kt, nodes, weights)[0]
    if case == "A":
        loss[2:, 1] = ground
    for m in range(2, shells+1):
        capture = _capture(m, kt, nodes, weights)
        a = loss[m, :m]
        b = source[m, :m]
        if m == 2:
            probability = np.zeros((2, 4))
            probability[1, 0] = 1.  # 2p produces Lyα, 2s decays by two photons
        elif protons > 0:
            microscopic = a.copy()
            if case == "B":
                microscopic[1] += ground[m-2]
            rates = _mixing(m, kt, protons, microscopic, nodes, weights)
            probability = _redistribute(a, b, *rates)
        else:
            probability = b / a[:, None]
        captures[m-1] = capture.sum()
        photons[m-1] = capture @ probability
        if m == shells:
            break

        # Every transition to m inherits its remaining line probabilities.
        upper = slice(m+1, None)
        plus, minus = _decays(m, np.arange(m+1., shells+1))
        loss[upper, 1:m+1] += plus
        loss[upper, :m] += minus
        source[upper, 1:m+1] += plus[:, :, None] * probability
        source[upper, :m-1] += minus[:, :m-1, None] * probability[1:]
        if m == 2:
            # A direct transition n=3,4,5 → n=2 emits its own Balmer photon.
            for line in range(1, 4):
                source[line+2, 1:3, line] += plus[line-1]
                source[line+2, :2, line] += minus[line-1]
    return Cascade(captures, photons, _tail(shells, kt))
