"""Postprocess spherical wind snapshots in physical units."""

from dataclasses import dataclass

import numpy as np

from .atoms import EV, K_B, M_H, equilibrium
from .ionization import check_fractions, electron_density, step, volumes
from .remap import advection, remap, source_weights
from .spectra import centers, free_free


@dataclass(frozen=True)
class Units:
    """One code unit of length (cm), speed (cm/s) and mass (g).

    mu fixes the temperature conversion used by the original hydro. Helium
    is the abundance by number relative to H. Assume every nucleus is H
    or He and each He nucleus has mass 4 M_H.
    """

    length: float
    speed: float
    mass: float
    mu: float = .61
    helium: float = .1

    def __post_init__(self):
        if (not all(0 < v < np.inf for v in (self.length, self.speed, self.mass, self.mu))
                or not 0 <= self.helium < np.inf):
            raise ValueError("Need positive finite unit scales, mu and nonnegative helium abundance")

    @property
    def time(self):
        return self.length/self.speed

    @property
    def energy(self):
        return self.mass*self.speed**2

    @property
    def temperature(self):
        return self.mu*M_H*self.speed**2/K_B

    @property
    def nH(self):
        return self.mass/self.length**3/(M_H*(1+4*self.helium))


def shell_source(bins, temperature, luminosity, cooling):
    """Assign group photon rates to shell cooling without exceeding its power."""
    energy = centers(bins)
    shape = (len(temperature), len(energy))
    if cooling is None:
        return np.zeros(shape)
    photons = np.asarray(cooling(bins, temperature, luminosity), float)
    if photons.shape != shape or not np.all(np.isfinite(photons) & (photons >= 0)):
        raise ValueError("Cooling spectrum must give nonnegative, finite photon rates [N,G]")
    if np.any(photons @ (energy*EV) > luminosity*(1+1.e-12)):
        raise ValueError("Cooling spectrum exceeds the archived bolometric shell power")
    return photons


def evolve(data, units, bins, stars, *, cooling=free_free, distributed=False, rays=2,
           substeps=1, remap_order=2, initial=None, wind=None, reservoir=None,
           save_flux=False, rtol=1.e-8):
    """Postprocess an open wind NPZ or simulate() result without modifying the hydro.

    bins are group edges in eV. stars holds photon rates [G] or [Nt-1,G].
    distributed=True spreads stellar emission uniformly within the source.
    cooling(bins, temperature, luminosity) returns photon rates [N,G].
    Default initial populations are in collisional equilibrium. Injected
    wind is fully ionized and outer inflow inherits the initial outer
    composition. Override each with a five-stage vector, or initial with
    [N,5]. Require inner_flux for a cooling flow with an accreting sink.

    By default a limited linear profile in each cell transports the ions.
    Use remap_order=1 for constant profiles. Increase substeps to refine
    the time integration, which remains first order. The cooling
    spectrum stays fixed throughout each interval. Positive rays sets the
    angular order for isotropic shell emission. See docs/radiation.md.
    """
    if not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if "geometry_kind" in data:
        raise ValueError("Radiation transport needs full spherical shells")
    if "cold_U" in data or "cold_classes" in data:
        raise ValueError("Single-phase ion advection cannot account for cloud mass exchange")
    t = np.asarray(data["t"])
    edges = np.asarray(data["edges"])
    mass = np.asarray(data["U"])[..., 0]
    q = np.asarray(data["q"])
    loss = np.diff(data["shell_radiated"], axis=0) * units.energy
    nt, n = mass.shape
    if (nt < 2 or n == 0 or t.shape != (nt,) or not np.all(np.diff(t) > 0)
            or edges.shape != (nt, n+1) or not np.all(np.diff(edges) > 0)
            or np.any(edges < 0) or q.shape != (nt, n, 4)
            or loss.shape != (nt-1, n) or np.any(loss < 0)
            or not np.all(mass > 0) or not np.all(q[..., 2] > 0)
            or any(not np.isfinite(a).all() for a in (t, edges, mass, q, loss))):
        raise ValueError("Need increasing times and radii, physical gas and cumulative shell_radiated")
    if not np.allclose(q[..., 0]*volumes(edges), mass, rtol=1.e-7, atol=0):
        raise ValueError("Expected full spherical shells with mass = density times volume")

    injection, sinks = advection(data)
    energy = centers(bins)
    stars = np.asarray(stars, float)
    if stars.shape not in ((len(energy),), (nt-1, len(energy))):
        raise ValueError("Need stellar photon rates [G] or [Nt-1,G]")
    stars = np.broadcast_to(stars, (nt-1, len(energy)))
    weights = source_weights(edges[0], data["rsrc"])[:, None] if distributed else 1.
    T = units.temperature*q[..., 2]/q[..., 0]
    nH = units.nH*q[..., 0]
    x = equilibrium(T[0]) if initial is None else np.broadcast_to(check_fractions(initial), (n, 5))
    wind = check_fractions([0, 1, 0, 0, 1] if wind is None else wind)
    reservoir = check_fractions(x[-1] if reservoir is None else reservoir)
    if wind.shape != (5,) or reservoir.shape != (5,):
        raise ValueError("Need one five-stage composition per boundary")

    # Nuclei per code mass, for the local species budget under remapping.
    y = units.helium
    nuclei = units.mass/(M_H*(1+4*y)) * np.array([1., 1., y, y, y])
    # Transport a wind tracer alongside the ions to test the reconstruction.
    tracer = q[0, :, 3]
    wind = np.r_[wind, 1.]
    reservoir = np.r_[reservoir, 0.]
    tracers = [tracer]
    states = [x]
    intervals = []
    for i, dt_code in enumerate(np.diff(t)):
        dt = dt_code*units.time
        stellar = weights*stars[i]
        shells = shell_source(bins, .5*(T[i]+T[i+1]), loss[i]/dt, cooling)
        m_old = mass[i]
        # shell_source checked the power. Roundoff can leave a small
        # negative remainder when every photon falls within the groups.
        missing = np.maximum(loss[i]-dt*(shells @ (energy*EV)), 0.)
        total = dict(advected=np.zeros((n, 5)), bolometric=loss[i], unmodeled=missing)
        for k in range(1, substeps+1):
            f = k/substeps
            radius = (1-f)*edges[i] + f*edges[i+1]
            m = (1-f)*mass[i] + f*mass[i+1]
            temp = (1-f)*T[i] + f*T[i+1]
            moved = remap(np.column_stack((x, tracer)), m_old, m, injection*(dt_code/substeps),
                          sinks[i]/substeps, wind, reservoir, order=remap_order)
            moved, tracer = moved[:, :5], moved[:, 5]
            total["advected"] += nuclei*(m[:, None]*moved - m_old[:, None]*x)
            m_old = m
            out = step(radius*units.length, units.nH*m/volumes(radius), temp, moved,
                       dt/substeps, energy, stellar, shells, helium=units.helium,
                       rays=rays, rtol=rtol)
            x = out.pop("fractions")
            out.pop("ne")
            if not save_flux:
                out.pop("flux")
            # Rates and fluxes are time averages. Counts and energies add.
            for key, value in out.items():
                if key in ("flux", "photo_rate"):
                    value = value/substeps
                total[key] = total.get(key, 0) + value
        states.append(x)
        tracers.append(tracer)
        intervals.append(total)

    fractions = np.stack(states)
    result = dict(t=t*units.time, edges=edges*units.length, energy=energy, temperature=T,
                  nH=nH, fractions=fractions, helium=y, ne=electron_density(fractions, nH, y),
                  wind_fraction=np.stack(tracers), remap_order=remap_order)
    result.update({key: np.stack([row[key] for row in intervals]) for key in intervals[0]})
    return result


def check_budgets(result):
    """Maximum dimensionless photon, energy and ion discrepancies in evolve()."""
    r = result

    def error(difference, scale):
        return np.max(np.abs(difference) / np.where(scale > 0, scale, 1.))

    energy = r["energy"] * EV
    absorbed = r["absorbed"] @ energy
    heat = r["heat"].sum(axis=-1)
    potential = r["ionization_energy"].sum(axis=-1)
    loss = r["bolometric"].sum(axis=-1)
    wind = r["emitted"][:, 1] @ energy

    y = r["helium"]
    nuclei = (r["nH"] * volumes(r["edges"]))[..., None] * [1., 1., y, y, y]
    change = np.diff(nuclei*r["fractions"], axis=0) - r["advected"]
    net = r["photoionized"].sum(axis=1) + r["collisional"] - r["recombined"]
    h, he, he_plus = np.moveaxis(net, -1, 0)
    reaction = np.stack((-h, h, -he, he-he_plus, he_plus), axis=-1)
    return dict(photons=error(r["escaped"]+r["absorbed"]-r["emitted"], r["emitted"]),
                absorbed_energy=error(heat+potential-absorbed, absorbed),
                cooling_energy=error(wind+r["unmodeled"].sum(axis=-1)-loss, loss),
                ions=error(change-reaction, np.maximum(nuclei[:-1], nuclei[1:])))
