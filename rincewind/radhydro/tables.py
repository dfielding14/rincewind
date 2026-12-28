"""Atomic inputs. All charge states of an element are adjacent, neutral first."""

from importlib.resources import files
from typing import NamedTuple

import numpy as np

from ..radiation import atoms, spectra
from ..radiation.atoms import EV, K_B, M_H
from . import fine
from .exchange import Exchange, from_tables


class Plasma(NamedTuple):
    logT: np.ndarray
    impact: np.ndarray           # [temperature, ion] cm^3/s
    alpha: np.ndarray            # total recombination from this ion
    sigma: np.ndarray            # [ion, group] total absorbing cross section
    double: np.ndarray           # part of sigma ejecting two electrons
    power: np.ndarray            # [temperature, ion] bolometric erg cm^3/s
    bands: np.ndarray            # [temperature, ion, group] photons cm^3/s
    photon: np.ndarray           # [group] erg
    exchange: Exchange | None  # optional transfer of electrons with H and He
    members: np.ndarray          # [ion, element] membership
    element: np.ndarray          # [ion] index of element
    nuclei: np.ndarray           # [element] number of nuclei per gram
    weight: np.ndarray           # [ion] particles per gram at unit nuclei fraction
    electrons: np.ndarray        # [ion] charge times weight
    binding: np.ndarray          # [ion] cumulative ionization cost times weight
    neutral_lines: tuple | None = None  # collider indices, target indices, loss coefficients
    atomic_weight: np.ndarray | None = None  # mass per nucleus in hydrogen masses
    fine_structure: fine.Lines | None = None

    @property
    def atomic_numbers(self):
        """Count atomic stages of each element, excluding bound molecules."""
        atomic = self.binding >= 0.
        return (self.members.T @ atomic).astype(int)-1


def checked(value, shape, label):
    a = np.asarray(value, float)
    if a.shape != shape or not np.all(np.isfinite(a) & (a >= 0.)):
        raise ValueError(f"Expected finite nonnegative {label} of shape {shape}")
    return a


def neutral_lines(rates, shape, Z):
    """Pack the few target ions excited by neutral H and He into one table."""
    partners, targets, power = [], [], []
    for name, partner in (("cool_H0", 0), ("cool_He0", 2)):
        if name not in rates:
            continue
        if partner == 2 and 2 not in Z:
            raise ValueError("Neutral He excitation requires helium in the plasma")
        table = checked(rates[name], shape, name)
        active = np.flatnonzero(np.any(table > 0., axis=0))
        if active.size:
            partners.extend([partner]*len(active))
            targets.extend(active)
            power.append(table[:, active])
    if power:
        return np.asarray(partners), np.asarray(targets), np.hstack(power)


def plasma(rates, emission, *, fine_structure=None):
    """Build a low-density network. See docs/radhydro.md for table units.

    emission[T, ion, g] gives energy emitted per electron and emitting ion.
    The final entry on the group axis is bolometric, including all bands.
    Recombination emission belongs to the parent ion and includes release
    of its stored ionization energy. Collisional ionization stores energy
    in the gas and must not also appear as an emission coefficient.
    """
    Z = np.asarray(rates["Z"])
    if (Z.ndim != 1 or not Z.size or Z[0] != 1 or Z.dtype.kind not in "iu"
            or not np.all(np.diff(Z.astype(int)) > 0)):
        raise ValueError("Specify increasing atomic numbers, starting with hydrogen")
    abundance = checked(rates["abundance"], Z.shape, "abundances")
    weight = checked(rates["atomic_weight"], Z.shape, "masses in proton units")
    if abundance[0] != 1. or np.any(weight <= 0.):
        raise ValueError("Measure abundances relative to hydrogen and supply positive masses")
    nuclei = abundance/(M_H*(abundance @ weight))
    element = np.repeat(np.arange(len(Z)), Z+1)
    charge = np.concatenate([np.arange(z+1) for z in Z])
    members = np.eye(len(Z))[element]
    ni = len(element)
    threshold = checked(rates["threshold"], (ni,), "ionization thresholds")
    cost = np.concatenate([np.insert(np.cumsum(threshold[element == k])[:-1], 0, 0.)
                           for k in range(len(Z))])
    number = nuclei[element]
    energy = np.asarray(rates["energy"], float)
    knots = np.asarray(rates["logT"], float)
    for vec, length in [(knots, 2), (energy, 1)]:
        if (vec.ndim != 1 or len(vec) < length or not np.isfinite(vec).all()
                or not np.all(np.diff(vec) > 0)):
            raise ValueError("Need increasing log10(T/K) and group energies [eV]")
    if knots[0] < -300 or knots[-1] > 300:
        raise ValueError("logT must contain logarithms of temperatures in Kelvin")
    if energy[0] <= 0.:
        raise ValueError("Photon energies must be positive")
    shape = (len(knots), ni)
    impact = checked(rates["impact"], shape, "impact rates")
    alpha = checked(rates["recombination"], shape, "recombination rates")
    sigma = checked(rates["sigma"], (ni, len(energy)), "cross sections")
    double = checked(rates.get("sigma2", np.zeros_like(sigma)), sigma.shape,
                     "two-electron cross sections")
    bare = charge == Z[element]
    if (impact[:, bare].any() or sigma[bare].any() or threshold[bare].any()
            or alpha[:, charge == 0].any() or double[charge >= Z[element]-1].any()
            or (threshold[~bare] <= 0).any()):
        raise ValueError("A transition crosses an element boundary or lacks an energy")
    for cross, edge in [(sigma, threshold), (double, threshold + np.roll(threshold, -1))]:
        if np.any((cross > 0) & (energy < edge[:, None]*(1.-1.e-12))):
            raise ValueError("Photoionization below its energy threshold")
    emitted = checked(emission, (*shape, len(energy)+1), "emission powers")
    power = emitted[..., -1]
    if np.any(emitted[..., :-1].sum(axis=-1) > (1+1.e-12)*power):
        raise ValueError("Emission in photon bands exceeds bolometric emission")
    # Every radiative capture returns at least the binding energy.
    # Omitting this light would silently turn recombination into heat.
    capture = alpha * (np.roll(threshold, 1)*EV)
    if np.any(power < (1-1.e-10)*capture):
        raise ValueError("Include recombination binding energy in bolometric emission")
    bands = emitted[..., :-1]/(energy*EV)
    net = Plasma(knots, impact, alpha, sigma+double, double, power,
                 bands, energy*EV, from_tables(rates, charge, bare, threshold),
                 members, element, nuclei, number,
                 number*charge, number*cost*EV, neutral_lines(rates, shape, Z), weight)
    if fine_structure is not None:
        net = net._replace(fine_structure=fine.prepare(net, fine_structure))
    return net


def hydrogen(edges=None):
    """Pure-H demonstration with approximate recombination light and Ly-alpha.

    Use tabulated multi-ion spectra for quantitative galactic wind work.
    """
    edges = spectra.groups(2) if edges is None else np.asarray(edges)
    energy = spectra.centers(edges)
    if edges[0] < atoms.THRESHOLD[0]:
        raise ValueError("The H demonstration models only the ionizing continuum")
    T = np.geomspace(100., 1.e9, 281)
    impact, alpha = (a[:, 0] for a in atoms.rates(T))
    threshold = atoms.THRESHOLD[0]
    cross = atoms.cross_sections(energy)[0]
    zero = np.zeros(len(T))
    rates = dict(Z=[1], abundance=[1.], atomic_weight=[1.], logT=np.log10(T),
                 threshold=[threshold, 0.], energy=energy,
                 impact=np.column_stack((impact, zero)),
                 recombination=np.column_stack((zero, alpha)),
                 sigma=np.stack((cross, np.zeros_like(cross))))
    L = np.zeros((len(T), 2, len(energy)+1))
    # Excitation emits below the H edge. Set a constant free-free Gaunt factor.
    L[:, 0, -1] = 7.5e-19*np.exp(-118348/T)/(1+np.sqrt(T/1.e5))
    ff = 1.426e-27*1.2*np.sqrt(T)
    # Mean electron energy for the Maxwellian capture rate alpha(T).
    excess = K_B*T*(1.5 + np.gradient(np.log(alpha), np.log(T)))
    rec = alpha*(threshold*EV + excess)
    L[:, 1, -1] = ff+rec
    L[:, 1, :-1] = spectra.free_free(edges, T, ff) * (EV*energy)
    # Assign 40% of recombinations to direct ground-state capture.
    i = np.searchsorted(edges, threshold + excess/EV, side="right")-1
    valid = (i >= 0) & (i < len(energy))
    L[valid, 1, i[valid]] += .4*rec[valid]
    return plasma(rates, L)


def solar_cooling(model="gnat"):
    """Return temperatures [K] and CIE losses per n_H² [erg cm³/s].

    "gnat" uses Gnat & Sternberg (2007). "cloudy" uses Cloudy C17.03
    with the same ten elements and abundances. Pass the pair as cie_curve
    in mode="cie". The plasma still sets the equation of state.
    """
    tables = {"gnat": "solar.txt", "cloudy": "solar-cloudy.txt"}
    if model not in tables:
        raise ValueError("Choose 'gnat' or 'cloudy' for solar CIE cooling")
    with files(__package__).joinpath(tables[model]).open() as data:
        temperature, coefficient = np.loadtxt(data, unpack=True)
    return temperature, coefficient
